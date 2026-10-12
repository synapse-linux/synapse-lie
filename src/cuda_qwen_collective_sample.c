/* SPDX-License-Identifier: MIT */
/* Original main sample_streams and prompt _joined sample_rows binding. */
#include "cuda_qwen_collective_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID;}
static uint32_t maximum(const lie_cuda_qwen_collective *p) {return p->sizes.slots.buffers.roles[LIE_QWB_DECODE].options.rows+p->options.slots;}
static int overlap(const void *a,size_t n,const void *b,size_t m) {uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return n && m && (x<=y?y-x<n:x-y<m);}
lie_status lie_cuda_qwen_collective_sample_prepare(lie_cuda_qwen_collective *p,const lie_draft_sampling *sampling,uint32_t n,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));lie_qwen_request_policy_status policy;TRY(lie_qwen_request_policy_snapshot(p->policy,&policy,e));
    if(p->phase!=LIE_QCOL_IDLE || p->sampler || p->rounds || p->next_stream_id || policy.free_slots!=p->options.slots || !sampling || n!=p->options.slots)
        return fail(e,"Main sampling requires original startup with no admitted request");
    uint64_t metadata=(uint64_t)maximum(p)*(12+sizeof(lie_cuda_qwen_collective_sample));
    if(metadata>p->options.metadata_budget_bytes-p->sizes.metadata_bytes)return fail(e,"Main sampling metadata exceeds collective budget");
    lie_cuda_sampling_streams_options o={1,sizeof(o),n,p->options.depth+1,p->sizes.slots.buffers.roles[LIE_QWB_DECODE].options.rows,p->c->vocab,sampling,
        p->options.device_budget_bytes-p->sizes.device_bytes,p->options.pinned_budget_bytes-p->sizes.pinned_bytes,p->options.metadata_budget_bytes-p->sizes.metadata_bytes-metadata};
    p->phase=LIE_QCOL_FAILED;
    TRY(lie_cuda_sampling_streams_create(p->memory,p->completion,&o,&p->sampler,e));
    p->sampling_positions=calloc(maximum(p),8);p->sampling_tokens=calloc(maximum(p),4);p->samples=calloc(maximum(p),sizeof(*p->samples));
    if(!p->sampling_positions || !p->sampling_tokens || !p->samples)return fail(e,"Cannot allocate original collective sampling metadata");
    lie_cuda_sampling_streams_sizes z;TRY(lie_cuda_sampling_streams_sizes_get(p->sampler,&z,e));
    p->sizes.device_bytes+=z.device_bytes;p->sizes.pinned_bytes+=z.pinned_bytes;p->sizes.metadata_bytes+=z.metadata_bytes+metadata;
    memcpy(p->main_sampling,sampling,(size_t)n*sizeof(*sampling));
    /* Original room is captured after shared startup allocations. No request
     * or gate-held State exists yet; this does not reset a live policy. */
    TRY(lie_qwen_request_policy_close(&p->policy,e));TRY(lie_qcol_policy_create(p,e));p->phase=LIE_QCOL_IDLE;return LIE_OK;
}
lie_status lie_cuda_qwen_collective_sample_resources(lie_cuda_qwen_collective *p,lie_cuda_sampling_streams_sizes *out,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));if(!p->sampler)return fail(e,"Original collective sampling is not prepared");
    return lie_cuda_sampling_streams_sizes_get(p->sampler,out,e);
}
static lie_cuda_span guard(lie_cuda_qwen_collective *p) {
    return lie_qcol_slice(p->batch[p->batch[0].rows?0:1].flags[0],0,4);
}
lie_status lie_cuda_qwen_collective_sample_begin(lie_cuda_qwen_collective *p,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    if(p->phase!=LIE_QCOL_READY || lie_qcol_request_active(p) || !p->sampler || p->sample_valid)return fail(e,"Original collective sampling cannot begin");
    int32_t starts[LIE_QCOL_SLOTS+1]={0};lie_qcol_batch *b=p->batch;uint32_t grammar=0;
    for(uint32_t i=0;i<b->count;++i) {
        const lie_qcol_segment s=b->segments[i];if(!s.logits || s.at!=(uint32_t)starts[i])return fail(e,"Main sampling rows differ from original decode segments");
        starts[i+1]=starts[i]+(int32_t)s.rows;
        if(p->grammars[s.slot]) {
            lie_grammar_constraint_window *w=p->grammar_windows+s.slot;
            if(!(p->grammar_prepared&(1u<<s.slot)) || w->rows!=s.rows)return fail(e,"Original sampled rows have no prepared grammar window");
            TRY(lie_grammar_constraint_window_validate(p->grammars[s.slot],w,e));grammar=1;
        }
        for(uint32_t row=0;row<s.rows;++row) {
            uint32_t at=s.at+row;uint64_t position=(uint64_t)p->positions[s.slot]+row+1;
            p->sampling_positions[at]=position;p->samples[at]=(lie_cuda_qwen_collective_sample){s.slot,0,at,-1,position};
        }
    }
    if((uint32_t)starts[b->count]!=p->head_rows[0])return fail(e,"Main sampling head rows differ from original decode windows");
    p->sample_count=p->head_rows[0];p->sample_round=p->rounds;p->sample_joined=p->sampling_role=p->sampling_prompt=p->sample_serial=0;
    if(!b->count){p->sample_valid=1;p->phase=LIE_QCOL_SAMPLED;return LIE_OK;}
    if(grammar) {
        p->grammar_index=0;p->phase=LIE_QCOL_GRAMMAR;
        lie_status r=lie_qcol_grammar_step(p,e);if(r!=LIE_OK)p->phase=LIE_QCOL_FAILED;return r;
    }
    return lie_qcol_sample_submit(p,e);
}
lie_status lie_qcol_sample_submit(lie_cuda_qwen_collective *p,lie_error *e) {
    lie_qcol_batch *b=p->batch;int32_t starts[LIE_QCOL_SLOTS+1]={0};uint32_t slots[LIE_QCOL_SLOTS];
    for(uint32_t i=0;i<b->count;++i){slots[i]=b->segments[i].slot;starts[i+1]=starts[i]+(int32_t)b->segments[i].rows;}
    lie_cuda_sampling_streams_args a={.abi_version=1,.struct_bytes=sizeof(a),.streams=b->count,.source_rows=p->head_rows[0],
        .logits=lie_qcol_slice(b->b.tensors[LIE_QWB_LOGITS],0,(uint64_t)p->head_rows[0]*p->c->vocab*2),.guard=guard(p),
        .starts=starts,.slots=slots,.positions=p->sampling_positions};
    lie_status r=lie_cuda_sampling_streams_begin(p->sampler,&a,&p->sampling_ticket,e);
    if(r!=LIE_OK){lie_cuda_sampling_streams_status state;if(lie_cuda_sampling_streams_snapshot(p->sampler,&state,NULL)==LIE_OK && state.phase==LIE_SAMPLE_STREAMS_FAILED)p->phase=LIE_QCOL_FAILED;return r;}
    p->phase=LIE_QCOL_SAMPLING;return LIE_OK;
}
static lie_status prompt_next(lie_cuda_qwen_collective *p,lie_cuda_span masked,lie_error *e) {
    uint32_t row=p->sampling_prompt;
    if(row==p->head_rows[1]){p->sample_joined=p->sample_valid=1;p->phase=LIE_QCOL_IDLE;return LIE_OK;}
    lie_qcol_batch *b=p->batch+1;uint32_t ending=0,slot=UINT32_MAX;
    for(uint32_t i=0;i<b->count;++i)if(b->segments[i].logits && ending++==row){slot=b->segments[i].slot;break;}
    if(slot==UINT32_MAX)return fail(e,"Prompt sampling head has no original ending");
    uint32_t at=p->head_rows[0]+row;uint64_t position=p->positions[slot];
    p->sampling_positions[at]=position;p->samples[at]=(lie_cuda_qwen_collective_sample){slot,1,row,-1,position};
    const int32_t starts[]={0,1};
    lie_cuda_sampling_streams_args a={.abi_version=1,.struct_bytes=sizeof(a),.streams=1,.source_rows=1,.single=1,
        .logits=masked.data?masked:lie_qcol_slice(b->b.tensors[LIE_QWB_LOGITS],(uint64_t)row*p->c->vocab*2,(uint64_t)p->c->vocab*2),.guard=guard(p),
        .starts=starts,.slots=&slot,.positions=p->sampling_positions+at};
    TRY(lie_cuda_sampling_streams_begin(p->sampler,&a,&p->sampling_ticket,e));p->phase=LIE_QCOL_SAMPLING;return LIE_OK;
}
lie_status lie_cuda_qwen_collective_sample_join_begin(lie_cuda_qwen_collective *p,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    if(p->phase!=LIE_QCOL_IDLE || lie_qcol_request_active(p) || !p->sampler || !p->sample_valid || p->sample_joined || p->sample_round==UINT64_MAX || p->rounds!=p->sample_round+1)
        return fail(e,"Prompt joining requires checked original main commit");
    for(uint32_t i=0;i<p->batch[1].count;++i)if(p->batch[1].segments[i].logits && p->grammars[p->batch[1].segments[i].slot])
        return fail(e,"Bound original prompt grammar requires the serial request controller");
    p->sampling_role=1;p->sampling_prompt=p->sample_serial=0;p->sample_valid=0;
    lie_status r=prompt_next(p,(lie_cuda_span){0},e);if(r!=LIE_OK)p->phase=LIE_QCOL_FAILED;return r;
}
/* _joined consumes each completed prompt sample before drafting and before
 * launching the next prompt's sample. A masked row belongs to the same queue
 * and is retained by its core provider through capture and sampling retirement. */
lie_status lie_qcol_prompt_sample(lie_cuda_qwen_collective *p,lie_cuda_span logits,lie_error *e) {
    if(p->phase!=LIE_QCOL_IDLE || !p->sampler || !p->sample_valid || p->sample_joined ||
       p->sample_round==UINT64_MAX || p->rounds!=p->sample_round+1 ||
       (p->sampling_role && !p->sample_serial))return fail(e,"Serial prompt sampling requires checked main commit");
    if(!p->sampling_role){p->sampling_role=p->sample_serial=1;p->sampling_prompt=0;}
    if(p->sampling_prompt>=p->head_rows[1])return fail(e,"No serial prompt ending remains");
    p->sample_valid=0;lie_status r=prompt_next(p,logits,e);if(r!=LIE_OK)p->phase=LIE_QCOL_FAILED;return r;
}
lie_status lie_qcol_sample_step(lie_cuda_qwen_collective *p,lie_error *e) {
    uint32_t ready=0;TRY(lie_cuda_sampling_streams_observe(p->sampler,p->sampling_ticket,&ready,e));if(!ready)return LIE_OK;
    uint32_t rows=p->sampling_role?1:p->head_rows[0],at=p->sampling_role?p->head_rows[0]+p->sampling_prompt:0;
    TRY(lie_cuda_sampling_streams_take(p->sampler,p->sampling_ticket,p->sampling_tokens+at,rows,e));
    if(p->sampling_role)TRY(lie_qcol_grammar_retire(p,p->samples[at].slot,e));
    else for(uint32_t i=0;i<p->batch[0].count;++i)TRY(lie_qcol_grammar_retire(p,p->batch[0].segments[i].slot,e));
    for(uint32_t row=0;row<rows;++row)p->samples[at+row].token=p->sampling_tokens[at+row];
    if(!p->sampling_role){p->sample_valid=1;p->phase=LIE_QCOL_SAMPLED;return LIE_OK;}
    ++p->sampling_prompt;++p->sample_count;
    if(p->sample_serial){p->sample_valid=1;p->sample_joined=p->sampling_prompt==p->head_rows[1];p->phase=LIE_QCOL_IDLE;return LIE_OK;}
    return prompt_next(p,(lie_cuda_span){0},e);
}
lie_status lie_cuda_qwen_collective_sample_get(lie_cuda_qwen_collective *p,const lie_cuda_qwen_collective_sample **out,uint32_t *count,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    if(!p->sample_valid || (p->phase!=LIE_QCOL_SAMPLED && p->phase!=LIE_QCOL_IDLE) || !out || !count ||
       (uintptr_t)out%_Alignof(lie_cuda_qwen_collective_sample *) || (uintptr_t)count%4 ||
       overlap(out,sizeof(*out),count,4) || overlap(out,sizeof(*out),p,sizeof(*p)) || overlap(count,4,p,sizeof(*p)) ||
       overlap(out,sizeof(*out),p->samples,(size_t)maximum(p)*sizeof(*p->samples)) || overlap(count,4,p->samples,(size_t)maximum(p)*sizeof(*p->samples)))
        return fail(e,"Completed original collective samples are unavailable");
    *out=p->samples;*count=p->sample_count;return LIE_OK;
}
lie_status lie_cuda_qwen_collective_verify_sampled(lie_cuda_qwen_collective *p,const lie_cuda_qwen_collective_verification *requests,uint32_t count,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    if(p->phase!=LIE_QCOL_SAMPLED || !p->sample_valid || !requests || count!=p->batch[0].count || !count || count>LIE_QCOL_SLOTS ||
       (uintptr_t)requests%_Alignof(lie_cuda_qwen_collective_verification))return fail(e,"Original sampled verification cohort is unavailable");
    lie_cuda_qwen_collective_verification rows[LIE_QCOL_SLOTS];
    for(uint32_t i=0;i<count;++i) {
        lie_qcol_segment s=p->batch[0].segments[i];
        if(requests[i].sampled || requests[i].slot!=s.slot || requests[i].rows!=s.rows)return fail(e,"Sampled verification must use original producer rows");
        rows[i]=requests[i];rows[i].sampled=p->sampling_tokens+s.at;
    }
    return lie_cuda_qwen_collective_verify(p,rows,count,e);
}
