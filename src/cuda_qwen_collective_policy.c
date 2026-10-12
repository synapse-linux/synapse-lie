/* SPDX-License-Identifier: MIT */
/* Model bindings for the shared C17 policy. Original MultiDecoder admission
 * and State.cache_bytes at TensorFold pin17c73e18; upstream MIT notice is
 * retained in third_party/TensorFold-LICENSE. No numerical CPU forward. */
#include "cuda_qwen_collective_internal.h"
#include <stdio.h>
#include <string.h>
#include <math.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return r;
}
lie_status lie_qcol_policy_plan(uint32_t slots,uint32_t depth,uint64_t *out,lie_error *e) {
    lie_qwen_request_policy_options o={1,sizeof(o),slots,LIE_QCOL_KEPT,256,8192,depth,0,UINT64_C(2)<<30,UINT64_MAX};
    return lie_qwen_request_policy_plan(&o,out,e);
}
static lie_status live(void *ctx,uint64_t *out,lie_error *e) {
    lie_cuda_qwen_collective *p=ctx;lie_memory_live_result v;
    TRY(lie_qcol_prefix_check(p,e));
    TRY(lie_cuda_memory_live_snapshot(p->memory,&p->live_options,&v,e));
    *out=v.live_bytes;return LIE_OK;
}
static lie_status bytes(void *ctx,uint32_t slot,uint32_t rows,uint64_t *total,uint64_t *layer,lie_error *e) {
    lie_cuda_qwen_collective *p=ctx;(void)slot;(void)e;
    const lie_cuda_qwen_slot_layout *s=&p->sizes.slots.state;
    uint64_t row=0,index=s->cache_planes[5].element_bytes;
    for(unsigned f=0;f<5;++f)if(s->cache_planes[f].block_rows)row+=s->cache_planes[f].element_bytes;
    *layer=(uint64_t)rows*row+((uint64_t)rows+p->c->index_ratio-1)/p->c->index_ratio*index;
    *total=*layer*(s->attention_layers+s->has_mtp);return LIE_OK;
}
static lie_status observe(void *ctx,uint32_t slot,lie_qwen_request_policy_view *out,lie_error *e) {
    lie_cuda_qwen_collective *p=ctx;uint64_t total,layer;
    TRY(bytes(p,slot,p->capacities[slot],&total,&layer,e));
    /* Even after a partial resize, State.capacity/accounting remains the last
     * published extent, matching original exception accounting. Close owns
     * all partially allocated buffers; no failed state is reusable. */
    *out=(lie_qwen_request_policy_view){p->capacities[slot],p->options.capacity,p->positions[slot],p->mtp_positions[slot],total};
    return LIE_OK;
}
static lie_status resize(void *ctx,uint32_t slot,uint32_t rows,lie_error *e) {
    return lie_qcol_cache_resize(ctx,slot,rows,e);
}
static lie_status reset(void *ctx,uint32_t slot,lie_error *e) {
    return lie_qcol_state_reset(ctx,slot,e);
}
static void drop_kept(void *ctx,uint32_t slot) {
    lie_qcol_prefix_drop(ctx,slot);
}
static void ended(void *ctx,uint32_t slot,uint64_t sid) {
    lie_cuda_qwen_collective *p=ctx;(void)sid;p->ended_mask|=1u<<slot;
}
static lie_status empty(void *ctx,lie_error *e) {
    lie_cuda_qwen_collective *p=ctx;return lie_cuda_memory_empty(p->memory,e);
}
lie_status lie_qcol_policy_create(lie_cuda_qwen_collective *p,lie_error *e) {
    uint64_t room,metadata;TRY(live(p,&room,e));TRY(lie_qcol_policy_plan(p->options.slots,p->options.depth,&metadata,e));
    lie_qwen_request_policy_options o={1,sizeof(o),p->options.slots,LIE_QCOL_KEPT,256,8192,p->options.depth,room,UINT64_C(2)<<30,metadata};
    lie_qwen_request_policy_ops ops={1,sizeof(ops),live,observe,bytes,resize,reset,drop_kept,ended,empty};
    return lie_qwen_request_policy_create(&o,&ops,p,&p->policy,e);
}
lie_status lie_cuda_qwen_collective_admit(lie_cuda_qwen_collective *p,uint32_t prompt,uint32_t requested,
    uint32_t *slot,uint32_t *limit,uint32_t *accepted,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    if(p->phase!=LIE_QCOL_IDLE || lie_qcol_request_active(p) || !prompt || !slot || !limit || !accepted || slot==limit || slot==accepted || limit==accepted)
        return fail(e,LIE_INVALID,"Invalid collective request admission");
    uint32_t count;TRY(lie_qwen_request_policy_output_limit(p->options.capacity,prompt,p->options.depth,requested,&count,e));
    if(p->next_stream_id==UINT64_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Collective request ID exhausted");
    uint32_t busy=0;
    for(uint32_t i=0;i<p->options.slots;++i) {
        lie_qwen_request_slot_status s;TRY(lie_qwen_request_policy_slot(p->policy,i,&s,e));
        if(s.phase==LIE_QWEN_REQUEST_SLOT_FILLING || s.phase==LIE_QWEN_REQUEST_SLOT_LIVE)++busy;
        if(s.phase==LIE_QWEN_REQUEST_SLOT_LIVE && s.waiting) {*accepted=0;return LIE_OK;}
    }
    lie_qwen_request_policy_status policy;TRY(lie_qwen_request_policy_snapshot(p->policy,&policy,e));
    if(!policy.free_slots) {*accepted=0;return LIE_OK;}
    uint32_t at;TRY(lie_qwen_request_policy_acquire(p->policy,&at,e));p->phase=LIE_QCOL_FAILED;
    uint32_t fits;TRY(lie_qwen_request_policy_grow(p->policy,at,(uint64_t)prompt+p->options.depth+2u,!busy,UINT32_MAX,&fits,e));
    if(!fits) {
        lie_qwen_request_slot_status free_slot={.phase=LIE_QWEN_REQUEST_SLOT_FREE};TRY(lie_qwen_request_policy_set_slot(p->policy,at,&free_slot,e));
        p->phase=LIE_QCOL_IDLE;*accepted=0;return LIE_OK;
    }
    /* Original admit grows first, then prefill_begin performs e.reset even
     * for a newly constructed/free State. Keep that ordered reset here too;
     * a partial reset must not publish a successfully admitted request. */
    TRY(lie_qcol_state_reset(p,at,e));
    lie_qwen_request_slot_status filling={.phase=LIE_QWEN_REQUEST_SLOT_FILLING,.stream_id=p->next_stream_id};
    TRY(lie_qwen_request_policy_set_slot(p->policy,at,&filling,e));
    ++p->next_stream_id;p->prompt_rows[at]=prompt;p->output_limits[at]=count;p->ended_mask&=~(1u<<at);
    p->passed[at]=0;p->background[at]=0;
    p->phase=LIE_QCOL_IDLE;*slot=at;*limit=count;*accepted=1;return LIE_OK;
}
lie_status lie_cuda_qwen_collective_make_room(lie_cuda_qwen_collective *p,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));if(p->phase!=LIE_QCOL_IDLE || lie_qcol_request_active(p))return fail(e,LIE_INVALID,"Collective round has not retired");
    p->verify_valid=p->sample_valid=0;
    p->phase=LIE_QCOL_FAILED;const uint32_t *ended_slots;uint32_t count;
    TRY(lie_qwen_request_policy_make_room(p->policy,&ended_slots,&count,e));
    TRY(lie_qcol_prefix_check(p,e));
    (void)ended_slots;(void)count;p->phase=LIE_QCOL_IDLE;return LIE_OK;
}
lie_status lie_cuda_qwen_collective_admission_snapshot(lie_cuda_qwen_collective *p,lie_cuda_qwen_collective_admission_status *out,lie_error *e) {
    TRY(lie_qcol_owner(p,1,e));if(!out || !p->policy)return fail(e,LIE_INVALID,"Collective admission is unavailable");
    lie_cuda_qwen_collective_admission_status v={.ended_mask=p->ended_mask};
    TRY(lie_qwen_request_policy_snapshot(p->policy,&v.policy,e));
    for(uint32_t i=0;i<p->options.slots;++i)TRY(lie_qwen_request_policy_slot(p->policy,i,v.slots+i,e));
    memcpy(v.capacities,p->capacities,sizeof(v.capacities));memcpy(v.prompt_rows,p->prompt_rows,sizeof(v.prompt_rows));memcpy(v.output_limits,p->output_limits,sizeof(v.output_limits));
    *out=v;return LIE_OK;
}
static lie_prompt_policy_options prompt_options(const lie_cuda_qwen_collective *p) {
    return (lie_prompt_policy_options){p->options.prefill_rows,2048,128,16,8,p->decode_share};
}
lie_status lie_cuda_qwen_collective_prompt_select(lie_cuda_qwen_collective *p,lie_prompt_policy_piece *out,uint32_t capacity,uint32_t *count,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));if(p->phase!=LIE_QCOL_IDLE)return fail(e,LIE_INVALID,"Prompt selection requires an idle collective");
    lie_prompt_policy_request requests[16];uint32_t n=0,live=0;
    for(uint32_t i=0;i<p->options.slots;++i) {
        lie_qwen_request_slot_status s;TRY(lie_qwen_request_policy_slot(p->policy,i,&s,e));
        live|=s.phase==LIE_QWEN_REQUEST_SLOT_LIVE && !s.done;
        if(s.phase==LIE_QWEN_REQUEST_SLOT_FILLING)requests[n++]=(lie_prompt_policy_request){i,p->positions[i],p->prompt_rows[i],lie_qcol_prefix_stop(p,i,p->positions[i]),p->background[i],s.stream_id,p->passed[i]};
    }
    lie_prompt_policy_options o=prompt_options(p);return lie_prompt_policy_select(&o,&p->prompt_timing,live,requests,n,out,capacity,count,e);
}
lie_status lie_cuda_qwen_collective_prompt_share(lie_cuda_qwen_collective *p,double share,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));if(p->phase!=LIE_QCOL_IDLE || !isfinite(share) || share<0)return fail(e,LIE_INVALID,"Invalid collective decode share");
    p->decode_share=share;return LIE_OK;
}
lie_status lie_cuda_qwen_collective_prompt_forecast(lie_cuda_qwen_collective *p,lie_prompt_policy_piece *out,uint32_t capacity,uint32_t *count,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));if(p->phase!=LIE_QCOL_IDLE && p->phase!=LIE_QCOL_IO && p->phase!=LIE_QCOL_RUNNABLE)return fail(e,LIE_INVALID,"Prompt forecast requires an idle or staged collective");
    lie_prompt_policy_request requests[16];lie_prompt_policy_piece pieces[16];uint32_t n=0;
    if(p->c->ple_count && p->phase==LIE_QCOL_IDLE) {
        TRY(lie_cuda_qwen_collective_prompt_select(p,pieces,16,&n,e));
        for(uint32_t i=0;i<n;++i)requests[i]=(lie_prompt_policy_request){.slot=pieces[i].slot,.start=pieces[i].start,.length=p->prompt_rows[pieces[i].slot]};
    } else if(p->c->ple_count)for(uint32_t i=0;i<p->batch[1].count;++i) {
        lie_qcol_segment s=p->batch[1].segments[i];uint32_t start=p->positions[s.slot];
        requests[n]=(lie_prompt_policy_request){.slot=s.slot,.start=start,.length=p->prompt_rows[s.slot]};
        pieces[n++]=(lie_prompt_policy_piece){s.slot,start,s.rows,s.logits};
    }
    return lie_prompt_policy_forecast(p->options.prefill_rows,requests,n,pieces,n,out,capacity,count,e);
}
lie_status lie_cuda_qwen_collective_decode_select(lie_cuda_qwen_collective *p,uint32_t *out,uint32_t capacity,uint32_t *count,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));if(p->phase!=LIE_QCOL_IDLE || !count || (capacity && !out))return fail(e,LIE_INVALID,"Invalid collective decode selection");
    uint32_t slots[16],n=0;
    for(uint32_t i=0;i<p->options.slots;++i) {
        lie_qwen_request_slot_status s;TRY(lie_qwen_request_policy_slot(p->policy,i,&s,e));
        if(s.phase!=LIE_QWEN_REQUEST_SLOT_LIVE || s.done || s.waiting)continue;
        uint32_t at=n;while(at && p->joined[slots[at-1]]>p->joined[i]) {slots[at]=slots[at-1];--at;}slots[at]=i;++n;
    }
    if(n>capacity)return fail(e,LIE_RESOURCE_LIMIT,"Collective decode slot destination is too small");
    if(n)memmove(out,slots,(size_t)n*sizeof(*out));
    *count=n;return LIE_OK;
}
lie_status lie_cuda_qwen_collective_prompt_background(lie_cuda_qwen_collective *p,uint32_t slot,uint32_t background,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));if(p->phase!=LIE_QCOL_IDLE || slot>=p->options.slots || background>1)return fail(e,LIE_INVALID,"Invalid collective prompt priority");
    lie_qwen_request_slot_status s;TRY(lie_qwen_request_policy_slot(p->policy,slot,&s,e));if(s.phase!=LIE_QWEN_REQUEST_SLOT_FILLING)return fail(e,LIE_INVALID,"Prompt priority needs a filling request");
    p->background[slot]=background;return LIE_OK;
}
lie_status lie_cuda_qwen_collective_prompt_timed(lie_cuda_qwen_collective *p,uint64_t duration,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));if(p->phase!=LIE_QCOL_IDLE || !p->batch[0].rows || !p->rounds || p->timed_round==p->rounds)
        return fail(e,LIE_INVALID,"No untimed completed collective decode round");
    TRY(lie_prompt_policy_timed(&p->prompt_timing,(double)duration/1e9,p->batch[1].rows,e));p->timed_round=p->rounds;return LIE_OK;
}
lie_status lie_cuda_qwen_collective_prompt_snapshot(lie_cuda_qwen_collective *p,lie_cuda_qwen_collective_prompt_status *out,lie_error *e) {
    TRY(lie_qcol_owner(p,1,e));if(!out)return fail(e,LIE_INVALID,"Missing collective prompt snapshot");
    uint32_t live=0;for(uint32_t i=0;i<p->options.slots;++i) {lie_qwen_request_slot_status s;TRY(lie_qwen_request_policy_slot(p->policy,i,&s,e));live|=s.phase==LIE_QWEN_REQUEST_SLOT_LIVE && !s.done;}
    lie_cuda_qwen_collective_prompt_status v={.timing=p->prompt_timing,.decode_share=p->decode_share,.timed_round=p->timed_round};
    lie_prompt_policy_options o=prompt_options(p);TRY(lie_prompt_policy_limit(&o,&p->prompt_timing,live,&v.row_limit,e));
    memcpy(v.passed,p->passed,sizeof(v.passed));memcpy(v.background,p->background,sizeof(v.background));*out=v;return LIE_OK;
}
