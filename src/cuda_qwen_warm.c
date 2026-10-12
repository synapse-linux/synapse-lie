/* SPDX-License-Identifier: MIT */
/* TensorFold17c73e18 MultiDecoder.warm over the actual shared C17 model/core.
 * Upstream MIT notice is retained in third_party/TensorFold-LICENSE. No CPU
 * numerical inference, extra queue/event/worker or client-owned warm engine. */
#include "lie/cuda_qwen_warm.h"
#include "cuda_qwen_collective_internal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
struct lie_qcol_warm {
    lie_cuda_qwen_warm_options options;
    lie_cuda_qwen_warm_status status;
    lie_draft_sampling saved[LIE_QCOL_SLOTS];
    lie_stream *request;
    int32_t *prompt;
    /* The selected prompt/forecast survives reactive staging retries. */
    lie_cuda_qwen_collective_window window,future;
    lie_cuda_qwen_collective_absorb absorb;
    uint32_t future_count,absorb_count,fill_prepared,fill_ending;
    uint32_t filling,ending,limit,cached,admission_timed;
    uint64_t bytes,stream_bytes,stream_base_bytes,prompt_bytes,last_ns,decode_started,prefill_started;
};
static lie_status fail(lie_error *e,lie_status r,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return r;
}
static int same_profile(lie_draft_sampling a,lie_draft_sampling b) {
    return a.present==b.present && (!a.present || (a.options.seed==b.options.seed &&
        a.options.temperature==b.options.temperature && a.options.top_k==b.options.top_k &&
        a.options.top_p==b.options.top_p && a.min_p==b.min_p));
}
static int overlaps(const void *a,uint64_t n,const void *b,uint64_t m) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return n && m && (x<=y?y-x<n:x-y<m);
}
static int output(lie_cuda_qwen_collective *p,const void *v,uint64_t bytes,uint32_t align) {
    uintptr_t at=(uintptr_t)v;return v && at%align==0 && bytes<=UINTPTR_MAX-at &&
        !overlaps(v,bytes,p,sizeof(*p)) && (!p->warm || (!overlaps(v,bytes,p->warm,sizeof(*p->warm)) &&
        !overlaps(v,bytes,p->warm->prompt,p->warm->prompt_bytes) && !overlaps(v,bytes,p->warm->request,p->warm->stream_base_bytes)));
}
static lie_status free_request(lie_cuda_qwen_collective *p,lie_error *e) {
    lie_qcol_warm *w=p->warm;
    if(w->request){TRY(lie_stream_close(&w->request,e));w->bytes-=w->stream_bytes;p->sizes.metadata_bytes-=w->stream_bytes;w->stream_bytes=0;}
    if(w->prompt){free(w->prompt);w->prompt=NULL;w->bytes-=w->prompt_bytes;p->sizes.metadata_bytes-=w->prompt_bytes;w->prompt_bytes=0;}
    return LIE_OK;
}
lie_status lie_qcol_warm_close(lie_cuda_qwen_collective *p,lie_error *e) {
    if(!p->warm)return LIE_OK;
    /* Enclosing close first drains THIS queue and releases request-controller
     * holds. A failure retains the helper and its owned Stream/prompt. */
    TRY(free_request(p,e));p->sizes.metadata_bytes-=p->warm->bytes;free(p->warm);p->warm=NULL;
    p->warm_active=p->warm_call=0;return LIE_OK;
}
lie_status lie_cuda_qwen_warm_begin(lie_cuda_qwen_collective *p,const lie_cuda_qwen_warm_options *o,uint64_t now,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    if(!o || o->abi_version!=1 || o->struct_bytes!=sizeof(*o) || o->stop_eos>1 || !isfinite(o->confidence) || o->confidence<0 || o->confidence>1 ||
       p->phase!=LIE_QCOL_IDLE || p->warm || p->warm_active || p->rounds || p->next_stream_id || !p->sampler || lie_qcol_request_active(p))
        return fail(e,LIE_INVALID,"Original warmup requires exclusive prepared startup");
    lie_qwen_request_policy_status policy;TRY(lie_qwen_request_policy_snapshot(p->policy,&policy,e));
    if(policy.free_slots!=p->options.slots || policy.kept_entries || p->prefix_count)
        return fail(e,LIE_INVALID,"Original warmup requires every State free with no remembered prefix");
    if(p->options.depth && p->sizes.slots.state.has_mtp && (!p->draft_packet || !p->initial_packet || (p->draft_map && !p->initial_sample)))
        return fail(e,LIE_INVALID,"Original warmup requires the original MTP sampling producers even for AR clients");
    for(uint32_t i=0;i<p->options.slots;++i)if(p->draft_packet && !same_profile(p->main_sampling[i],p->draft_sampling[i]))
        return fail(e,LIE_INVALID,"Original warmup requires one coherent sampling profile per Stream");
    if((uint64_t)p->options.depth+2>=p->options.capacity)return fail(e,LIE_INVALID,"Original warmup leaves no prompt/output room");
    /* MultiDecoder.warm uses prefill_rows + WARM_TAIL + 1 (WARM_TAIL=18).
     * Keep the final row: it creates the partial pass and interior kept cut. */
    uint64_t original=(uint64_t)p->options.prefill_rows+18+1,room=(uint64_t)p->options.capacity-p->options.depth-2;
    uint32_t n=(uint32_t)(original<room?original:room),limit;
    TRY(lie_qwen_request_policy_output_limit(p->options.capacity,n,p->options.depth,2,&limit,e));
    lie_stream_options stream={1,sizeof(stream),n,limit,p->options.depth,p->c->vocab,1,o->stop_eos,NULL,NULL,NULL,SIZE_MAX};
    size_t stream_bytes,base_bytes;TRY(lie_stream_plan(&stream,&base_bytes,e));
    if(p->copy_enabled)TRY(lie_stream_copy_plan(&stream,8,&stream_bytes,e));else stream_bytes=base_bytes;
    stream.metadata_budget_bytes=stream_bytes;
    uint64_t bytes=sizeof(lie_qcol_warm)+(uint64_t)n*4+stream_bytes;
    if(bytes>SIZE_MAX || bytes>p->options.metadata_budget_bytes-p->sizes.metadata_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Original warmup metadata exceeds collective budget");
    lie_qcol_warm *w=calloc(1,sizeof(*w));if(!w)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original warmup ownership");
    p->warm=w;w->options=*o;w->bytes=bytes;w->prompt_bytes=(uint64_t)n*4;w->stream_bytes=stream_bytes;w->stream_base_bytes=base_bytes;
    p->sizes.metadata_bytes+=bytes;w->last_ns=now;w->status=(lie_cuda_qwen_warm_status){.phase=LIE_QWARM_FILL,.prompt_rows=n,.started_ns=now};
    memcpy(w->saved,p->main_sampling,(size_t)p->options.slots*sizeof(*w->saved));
    w->prompt=calloc(n,4);if(!w->prompt){p->phase=LIE_QCOL_FAILED;w->status.phase=LIE_QWARM_FAILED;return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original zero-token warm prompt");}
    stream.prompt=w->prompt;lie_status r=lie_stream_create(&stream,&w->request,e);
    if(r==LIE_OK && p->copy_enabled)r=lie_stream_copy_prepare(w->request,8,e);
    if(r!=LIE_OK){p->phase=LIE_QCOL_FAILED;w->status.phase=LIE_QWARM_FAILED;return r;}
    lie_draft_sampling greedy[LIE_QCOL_SLOTS]={0};p->warm_active=p->warm_call=1;
    r=lie_cuda_qwen_collective_sampling_configure(p,greedy,p->options.slots,e);
    if(r==LIE_OK) {
        lie_cuda_qwen_text_request text={1,sizeof(text),n,2,1,0,w->prompt,NULL};uint32_t accepted;
        r=lie_cuda_qwen_collective_admit_text(p,&text,&w->status.slot,&w->limit,&w->cached,&accepted,e);
        if(r==LIE_OK && (!accepted || w->cached || w->limit!=limit))r=fail(e,LIE_BACKEND_FAILED,"Original synthetic warm request was not admitted");
    }
    /* MultiDecoder.round runs its room policy ONCE before _fill, then all
     * standalone prompt passes and the one live decode without another gate. */
    if(r==LIE_OK)r=lie_cuda_qwen_collective_make_room(p,e);
    p->warm_call=0;
    if(r!=LIE_OK){p->phase=LIE_QCOL_FAILED;w->status.phase=LIE_QWARM_FAILED;}return r;
}
static lie_status prepare_fill(lie_cuda_qwen_collective *p,lie_error *e) {
    lie_qcol_warm *w=p->warm;lie_prompt_policy_piece selected[16],forecast[16];uint32_t n,f;
    TRY(lie_cuda_qwen_collective_prompt_select(p,selected,16,&n,e));
    if(n!=1 || selected[0].slot!=w->status.slot)return fail(e,LIE_BACKEND_FAILED,"Original warm pass has an unexpected State selection");
    lie_prompt_policy_piece piece=selected[0];
    w->window=(lie_cuda_qwen_collective_window){piece.slot,1,piece.rows,piece.logits,w->prompt+piece.start};
    w->absorb_count=0;
    if(p->options.depth && p->sizes.slots.state.has_mtp && piece.rows>piece.logits) {
        w->absorb=(lie_cuda_qwen_collective_absorb){piece.slot,piece.rows-piece.logits,w->prompt+piece.start+1};w->absorb_count=1;
    }
    TRY(lie_cuda_qwen_collective_prompt_forecast(p,forecast,16,&f,e));
    if(f>1)return fail(e,LIE_BACKEND_FAILED,"Original warm forecast contains more than one State");
    w->future_count=f;
    if(f) {
        w->future=(lie_cuda_qwen_collective_window){forecast[0].slot,1,forecast[0].rows,forecast[0].logits,w->prompt+forecast[0].start};
        TRY(lie_cuda_qwen_collective_prompt_read_ahead(p,&w->window,1,&w->future,1,e));
    }
    w->fill_ending=piece.logits;w->fill_prepared=1;return LIE_OK;
}
static lie_status fill(lie_cuda_qwen_collective *p,lie_error *e) {
    lie_qcol_warm *w=p->warm;
    TRY(lie_cuda_qwen_collective_begin_absorbing(p,&w->window,1,w->future_count?&w->future:NULL,w->future_count,
        w->absorb_count?&w->absorb:NULL,w->absorb_count,e));
    w->fill_prepared=0;w->filling=1;w->ending=w->fill_ending;
    uint32_t slot=w->window.slot;
    if(p->checkpoints[slot] && p->checkpoints[slot]->interior)++w->status.interior_cuts;
    w->status.phase=LIE_QWARM_FORWARD;return LIE_OK;
}
static lie_status decode(lie_cuda_qwen_collective *p,uint64_t now,lie_error *e) {
    lie_qcol_warm *w=p->warm;lie_stream_status request;TRY(lie_stream_snapshot(w->request,&request,e));
    w->status.outputs=request.outputs;
    if(request.done){w->status.phase=LIE_QWARM_RETIRE;return LIE_OK;}
    const int32_t *tokens;uint32_t rows;TRY(lie_stream_window(w->request,&tokens,&rows,e));
    lie_cuda_qwen_collective_window window={w->status.slot,0,rows,1,tokens};
    TRY(lie_cuda_qwen_collective_begin(p,&window,1,e));
    w->filling=0;w->decode_started=now;w->status.phase=LIE_QWARM_FORWARD;return LIE_OK;
}
static lie_status retire(lie_cuda_qwen_collective *p,uint64_t now,lie_error *e) {
    lie_qcol_warm *w=p->warm;lie_stream_status request;TRY(lie_stream_snapshot(w->request,&request,e));w->status.outputs=request.outputs;
    /* This is original warm's drop_kept/shrink/free, not ordinary finish
     * which would preserve the synthetic prompt prefix for user requests. */
    TRY(lie_cuda_qwen_collective_forget(p,w->status.slot,e));TRY(free_request(p,e));
    TRY(lie_cuda_qwen_collective_sampling_configure(p,w->saved,p->options.slots,e));
    w->status.finished_ns=now;w->status.phase=LIE_QWARM_DONE;p->warm_active=0;return LIE_OK;
}
static lie_status progress(lie_cuda_qwen_collective *p,uint64_t now,lie_error *e) {
    lie_qcol_warm *w=p->warm;
    switch(w->status.phase) {
    case LIE_QWARM_FILL:
        if(!w->admission_timed){TRY(lie_stream_prefill(w->request,(double)now/1e9-(double)w->status.started_ns/1e9,0,e));w->admission_timed=1;}
        if(!w->fill_prepared){w->prefill_started=now;TRY(prepare_fill(p,e));}
        {uint32_t staging_ready=0;TRY(lie_cuda_qwen_collective_stage_ready(p,2,&staging_ready,e));if(!staging_ready)return LIE_OK;}
        return fill(p,e);
    case LIE_QWARM_FORWARD:
        if(p->phase!=LIE_QCOL_READY)return lie_cuda_qwen_collective_step(p,e);
        TRY(lie_cuda_qwen_collective_sample_begin(p,e));w->status.phase=LIE_QWARM_SAMPLE;return LIE_OK;
    case LIE_QWARM_SAMPLE:
        if(p->phase!=LIE_QCOL_SAMPLED)return lie_cuda_qwen_collective_step(p,e);
        if(w->filling){TRY(lie_cuda_qwen_collective_accept(p,e));w->status.phase=LIE_QWARM_COMMIT;}
        else {const lie_cuda_qwen_request request={.slot=w->status.slot,.stream=w->request};
            TRY(lie_cuda_qwen_requests_begin(p,&request,1,w->options.confidence,e));w->status.phase=LIE_QWARM_REQUEST;}
        return LIE_OK;
    case LIE_QWARM_COMMIT:
        if(p->phase!=LIE_QCOL_IDLE)return lie_cuda_qwen_collective_step(p,e);
        TRY(lie_stream_prefill(w->request,(double)now/1e9-(double)w->prefill_started/1e9,0,e));
        ++w->status.prefill_passes;
        if(!w->ending){w->status.phase=LIE_QWARM_FILL;return LIE_OK;}
        {const lie_cuda_qwen_prompt_request request={.request={.slot=w->status.slot,.stream=w->request}};
            TRY(lie_cuda_qwen_prompts_begin(p,&request,1,w->options.confidence,e));w->status.phase=LIE_QWARM_JOIN;return LIE_OK;}
    case LIE_QWARM_JOIN:
    case LIE_QWARM_REQUEST:
        {uint32_t done;TRY(lie_cuda_qwen_requests_step(p,now,&done,e));if(!done)return LIE_OK;
            if(w->status.phase==LIE_QWARM_JOIN)w->status.phase=LIE_QWARM_DECODE;
            else {++w->status.decode_rounds;TRY(lie_cuda_qwen_collective_prompt_timed(p,now-w->decode_started,e));w->status.phase=LIE_QWARM_RETIRE;}
            return LIE_OK;}
    case LIE_QWARM_DECODE:
        {uint32_t staging_ready=0;TRY(lie_cuda_qwen_collective_stage_ready(p,1,&staging_ready,e));if(!staging_ready)return LIE_OK;}
        return decode(p,now,e);
    case LIE_QWARM_RETIRE:return retire(p,now,e);
    case LIE_QWARM_DONE:return LIE_OK;
    default:return fail(e,LIE_BACKEND_FAILED,"Original warmup is poisoned");
    }
}
lie_status lie_cuda_qwen_warm_step(lie_cuda_qwen_collective *p,uint64_t now,uint32_t *done,lie_error *e) {
    TRY(lie_qcol_owner(p,1,e));
    if(!p->warm || !output(p,done,4,4) || now<p->warm->last_ns)return fail(e,LIE_INVALID,"Invalid original warm progress/result timestamp");
    if(p->phase==LIE_QCOL_FAILED || p->warm->status.phase==LIE_QWARM_FAILED)return fail(e,LIE_BACKEND_FAILED,"Original warmup is poisoned");
    p->warm->last_ns=now;p->warm_call=1;lie_status r=progress(p,now,e);p->warm_call=0;
    if(r!=LIE_OK){p->phase=LIE_QCOL_FAILED;p->warm->status.phase=LIE_QWARM_FAILED;return r;}
    *done=p->warm->status.phase==LIE_QWARM_DONE;return LIE_OK;
}
lie_status lie_cuda_qwen_warm_snapshot(lie_cuda_qwen_collective *p,lie_cuda_qwen_warm_status *out,lie_error *e) {
    TRY(lie_qcol_owner(p,1,e));if(!p->warm || !output(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_warm_status)))
        return fail(e,LIE_INVALID,"Invalid original warm status result");
    *out=p->warm->status;out->collective_phase=p->phase;return LIE_OK;
}
