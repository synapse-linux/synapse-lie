/* SPDX-License-Identifier: MIT */
/* Original MultiDecoder.round acceptance/drafting/emission order. */
#include "cuda_qwen_collective_internal.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID;}
static int loan(lie_cuda_qwen_collective *p,const void *v,size_t n,size_t align) {
    uintptr_t at=(uintptr_t)v,base=(uintptr_t)p;
    return v && at%align==0 && n<=UINTPTR_MAX-at && (at<=base?base-at>=n:at-base>=sizeof(*p));
}
static uint32_t ends(const lie_cuda_qwen_collective *p,lie_stream_status s,const int32_t **eos) {
    *eos=(const int32_t *)p->c->eos;return s.stop_eos?p->c->eos_count:0;
}
lie_status lie_cuda_qwen_requests_copy_configure(lie_cuda_qwen_collective *p,uint32_t enabled,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    if(enabled>1 || p->phase!=LIE_QCOL_IDLE || p->warm || p->rounds || p->next_stream_id || lie_qcol_request_active(p))
        return fail(e,"Original copy drafting configuration requires exclusive startup");
    p->copy_enabled=enabled;return LIE_OK;
}
static lie_status copy_binding(lie_cuda_qwen_collective *p,lie_stream_status s,lie_stream_resources resources,lie_error *e) {
    if((resources.copies.metadata_bytes && (!p->copy_enabled || !s.draft || resources.copies.min_match!=8)) ||
       (p->copy_enabled && s.draft && !resources.copies.metadata_bytes))
        return fail(e,"Request copy index differs from the original engine configuration");
    return LIE_OK;
}
lie_status lie_qcol_requests_release(lie_cuda_qwen_collective *p,lie_error *e) {
    if(p->active_capture) {
        if(p->phase!=LIE_QCOL_FAILED)return fail(e,"Original capture still retains the request source");
        TRY(lie_cuda_logprob_capture_abort(p->active_capture,e));p->active_capture=NULL;
    }
    for(uint32_t i=0;i<p->request_status.streams;++i)if(p->request_retained&(1u<<i)) {
        TRY(lie_stream_release(p->requests[i].stream,e));p->request_retained&=~(1u<<i);
    }
    return LIE_OK;
}
static lie_status decode_capture_next(lie_cuda_qwen_collective *p,lie_error *e) {
    while(p->request_index<p->request_status.streams) {
        uint32_t i=p->request_index;const lie_cuda_qwen_request *r=p->requests+i;
        lie_qcol_segment s=p->batch[0].segments[i];uint32_t kept=p->verified[i].kept;
        if(p->probabilities[r->slot]) {
            size_t at=(size_t)r->slot*(p->options.depth+1);
            lie_cuda_span logits=lie_qcol_slice(p->batch[0].b.tensors[LIE_QWB_LOGITS],0,(uint64_t)p->head_rows[0]*p->c->vocab*2);
            p->active_capture=p->logprob_slots[r->slot];
            TRY(lie_cuda_logprob_capture_begin(p->active_capture,logits,p->head_rows[0],p->verified[i].tokens,p->verify_positions+at,
                p->verify_rows+at,kept,p->batch[0].flags[0],p->probabilities[r->slot],e));
            p->request_status.phase=LIE_QREQUEST_CAPTURE;return LIE_OK;
        }
        if(r->capture) {
            lie_cuda_span logits=lie_qcol_slice(p->batch[0].b.tensors[LIE_QWB_LOGITS],(uint64_t)s.at*p->c->vocab*2,(uint64_t)kept*p->c->vocab*2);
            p->request_callback=1;lie_status captured=r->capture(r->user,logits,p->verified[i].tokens,p->sampling_positions+s.at,kept,e);p->request_callback=0;TRY(captured);
        }
        ++p->request_index;
    }
    /* Every concrete collector has completed ALL original HOST frontiers.
     * Only now may keep/State commit publish any selected request. */
    p->request_status.phase=LIE_QREQUEST_COMMIT;return lie_qcol_accept_prefix(p,e);
}
static lie_status decode_capture_step(lie_cuda_qwen_collective *p,lie_error *e) {
    if(!p->active_capture)return fail(e,"Original decode capture has no retained owner");
    uint32_t ready;TRY(lie_cuda_logprob_capture_observe(p->active_capture,&ready,e));if(!ready)return LIE_OK;
    TRY(lie_cuda_logprob_capture_take(p->active_capture,e));p->active_capture=NULL;++p->request_index;
    return decode_capture_next(p,e);
}
lie_status lie_qcol_requests_copies(lie_cuda_qwen_collective *p,const lie_draft_chain_window *windows,uint32_t n,lie_error *e) {
    if(!p->copy_enabled || p->request_status.phase!=LIE_QREQUEST_DRAFT)return LIE_OK;
    for(uint32_t j=0;j<n;++j) {
        uint32_t i=0;while(i<p->request_status.streams && p->requests[i].slot!=windows[j].slot)++i;
        if(i==p->request_status.streams)return fail(e,"Absorbed draft has no retained original request");
        const lie_cuda_qwen_request *r=p->requests+i;
        if(r->copy_count)continue; /* Explicit lower-level proposal, no owned index. */
        lie_stream_status state;TRY(lie_stream_snapshot(r->stream,&state,e));
        const lie_cuda_qwen_collective_verified *v=p->verified+i;
        if(state.count-state.outputs<v->kept)return fail(e,"Copy context exceeds the remaining output count");
        uint32_t room=state.count-state.outputs-v->kept;if(room>p->options.depth)room=p->options.depth;
        const int32_t *tokens;uint32_t count;
        TRY(lie_stream_copy_propose(r->stream,v->tokens,v->kept,room,&tokens,&count,e));
        TRY(lie_draft_chain_copies(p->draft_chain,r->slot,tokens,count,e));
    }
    return LIE_OK;
}
static lie_status begin(lie_cuda_qwen_collective *p,const lie_cuda_qwen_request *requests,uint32_t n,double confidence,lie_error *e) {
    if(p->phase!=LIE_QCOL_SAMPLED || !p->sample_valid || lie_qcol_request_active(p) || !n || n!=p->batch[0].count || n>LIE_QCOL_SLOTS ||
       !loan(p,requests,(size_t)n*sizeof(*requests),_Alignof(lie_cuda_qwen_request)) || !isfinite(confidence) || confidence<0 || confidence>1)
        return fail(e,"Original request completion requires a sampled decode cohort");
    lie_cuda_qwen_collective_verification v[LIE_QCOL_SLOTS];
    for(uint32_t i=0;i<n;++i) {
        lie_qcol_segment s=p->batch[0].segments[i];const lie_cuda_qwen_request *r=requests+i;
        if(r->slot!=s.slot || r->slot>=p->options.slots)return fail(e,"Original request slot differs from its sampled State");
        TRY(lie_qcol_grammar_validate_request(p,r->slot,r->stream,r->advance!=NULL,e));
        if(p->grammars[r->slot])TRY(lie_grammar_constraint_window_validate(p->grammars[r->slot],p->grammar_windows+r->slot,e));
        lie_stream_status state;TRY(lie_stream_snapshot(r->stream,&state,e));
        lie_stream_resources resources;TRY(lie_stream_resources_get(r->stream,&resources,e));
        TRY(copy_binding(p,state,resources,e));
        if(p->probabilities[r->slot]) {
            if(r->capture)return fail(e,"Concrete probabilities cannot coexist with a legacy capture hook");
            TRY(lie_cuda_logprob_capture_binding(p->logprob_slots[r->slot],p->memory,p->completion,p->c->vocab,s.rows,p->head_rows[0],p->probabilities[r->slot],e));
        }
        if(r->slot!=s.slot || state.done || !state.started || !state.outputs || state.vocabulary!=p->c->vocab || state.depth!=p->options.depth ||
           state.prompt_rows!=p->prompt_rows[s.slot] || state.count>p->output_limits[s.slot] || state.outputs>=state.count ||
           r->copy_count>p->options.depth || (r->copy_count && (!loan(p,r->copy_tokens,(size_t)r->copy_count*4,4) || resources.copies.metadata_bytes)))return fail(e,"Original request metadata differs from its sampled State");
        const int32_t *window;uint32_t rows;TRY(lie_stream_window(r->stream,&window,&rows,e));
        const int32_t *ids=(const int32_t *)p->batch[0].b.tensors[LIE_QWB_IDS_HOST].data+s.at;
        if(rows!=s.rows || memcmp(window,ids,(size_t)rows*4))return fail(e,"Original request window differs from executed tokens");
        if(state.draft && state.count-state.outputs>1 && p->options.depth && p->draft_chain && !p->draft_packet)
            return fail(e,"Original chained request sampling is not admitted");
        for(uint32_t j=0;j<i;++j)if(r->stream==requests[j].stream)return fail(e,"Original request streams must be distinct");
        for(uint32_t j=0;j<r->copy_count;++j)if(r->copy_tokens[j]<0 || (uint32_t)r->copy_tokens[j]>=p->c->vocab)return fail(e,"Copy proposal is outside vocabulary");
        const int32_t *eos;uint32_t eos_n=ends(p,state,&eos);
        v[i]=(lie_cuda_qwen_collective_verification){s.slot,s.rows,state.count-state.outputs,eos_n,p->sampling_tokens+s.at,eos};
    }
    p->request_status=(lie_cuda_qwen_request_status){.phase=LIE_QREQUEST_CAPTURE,.streams=n,.round=p->rounds+1};p->request_confidence=confidence;
    p->request_prompt=p->request_index=0;
    memcpy(p->requests,requests,(size_t)n*sizeof(*requests));
    for(uint32_t i=0;i<n;++i){TRY(lie_stream_hold(p->requests[i].stream,e));p->request_retained|=1u<<i;}
    TRY(lie_qcol_verify_plan(p,v,n,e));
    return decode_capture_next(p,e);
}
lie_status lie_cuda_qwen_requests_begin(lie_cuda_qwen_collective *p,const lie_cuda_qwen_request *requests,uint32_t n,double confidence,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));lie_status r=begin(p,requests,n,confidence,e);
    if(r!=LIE_OK && p->request_retained){p->request_status.phase=LIE_QREQUEST_FAILED;p->phase=LIE_QCOL_FAILED;}return r;
}
static lie_cuda_span prompt_row(lie_cuda_qwen_collective *p,uint32_t row) {
    return lie_qcol_slice(p->batch[1].b.tensors[LIE_QWB_LOGITS],(uint64_t)row*p->c->vocab*2,(uint64_t)p->c->vocab*2);
}
static lie_status prompt_sample(lie_cuda_qwen_collective *p,lie_error *e) {
    uint32_t i=p->request_index;
    if(i==p->request_status.streams) {
        TRY(lie_qcol_requests_release(p,e));p->request_status.phase=LIE_QREQUEST_DONE;return LIE_OK;
    }
    lie_cuda_span logits=prompt_row(p,i);
    if(p->grammars[p->requests[i].slot]) {
        p->prompt_logits[i]=logits;
        TRY(lie_qcol_grammar_prompt_begin(p,p->requests[i].slot,logits,e));
        p->request_status.phase=LIE_QREQUEST_PROMPT_MASK;return LIE_OK;
    }
    if(p->prompt_masks[i]) {
        lie_cuda_span masked={0};p->request_callback=1;
        lie_status r=p->prompt_masks[i](p->requests[i].user,logits,p->prompt_rows[p->requests[i].slot],&masked,e);
        p->request_callback=0;TRY(r);
        if(!masked.data || masked.bytes<(uint64_t)p->c->vocab*2)return fail(e,"Prompt mask returned an incomplete DEVICE row");
        logits=masked;
    }
    /* Keep the exact masked logits for the capture provider after the
     * sample has retired. Main prefill storage is never rebound here. */
    p->prompt_logits[i]=logits;TRY(lie_qcol_prompt_sample(p,logits,e));
    p->request_status.phase=LIE_QREQUEST_PROMPT_SAMPLE;return LIE_OK;
}
lie_status lie_cuda_qwen_prompts_begin(lie_cuda_qwen_collective *p,const lie_cuda_qwen_prompt_request *requests,uint32_t n,double confidence,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    if(p->phase!=LIE_QCOL_IDLE || lie_qcol_request_active(p) || !p->sampler || !p->sample_valid || p->sample_joined || p->sampling_role ||
       !n || n!=p->head_rows[1] || n>LIE_QCOL_SLOTS || !loan(p,requests,(size_t)n*sizeof(*requests),_Alignof(lie_cuda_qwen_prompt_request)) ||
       !isfinite(confidence) || confidence<0 || confidence>1)return fail(e,"Original prompt joining requires checked committed endings");
    uint32_t i=0;
    for(uint32_t j=0;j<p->batch[1].count;++j)if(p->batch[1].segments[j].logits) {
        uint32_t slot=p->batch[1].segments[j].slot;const lie_cuda_qwen_request *r=&requests[i].request;
        if(r->slot!=slot || r->slot>=p->options.slots)return fail(e,"Prompt request slot differs from its retired State");
        TRY(lie_qcol_grammar_validate_request(p,r->slot,r->stream,r->advance!=NULL || requests[i].mask!=NULL,e));
        lie_stream_status state;TRY(lie_stream_snapshot(r->stream,&state,e));
        lie_stream_resources resources;TRY(lie_stream_resources_get(r->stream,&resources,e));TRY(copy_binding(p,state,resources,e));
        if(p->probabilities[r->slot]) {
            if(r->capture)return fail(e,"Concrete prompt probabilities cannot coexist with a legacy capture hook");
            TRY(lie_cuda_logprob_capture_binding(p->logprob_slots[r->slot],p->memory,p->completion,p->c->vocab,1,1,p->probabilities[r->slot],e));
        }
        if(r->slot!=slot || state.started || state.done || state.outputs || state.vocabulary!=p->c->vocab || state.depth!=p->options.depth ||
           state.prompt_rows!=p->prompt_rows[slot] || state.count>p->output_limits[slot] || r->copy_count)
            return fail(e,"Prompt stream metadata differs from its retired State");
        if(state.draft && state.count>1 && p->options.depth && p->sizes.slots.state.has_mtp && (!p->initial_packet || (p->draft_map?!p->initial_sample:!p->sampler) ||
           !p->absorb_complete || !p->prompt_lasts[slot].data))return fail(e,"Original initial draft producer is not admitted");
        for(uint32_t k=0;k<i;++k)if(r->stream==requests[k].request.stream)return fail(e,"Prompt streams must be distinct");
        ++i;
    }
    if(i!=n)return fail(e,"Prompt ending count differs from the head");
    p->request_status=(lie_cuda_qwen_request_status){.phase=LIE_QREQUEST_PROMPT_SAMPLE,.streams=n,.round=p->rounds};
    p->request_confidence=confidence;p->request_prompt=1;p->request_index=0;
    lie_status r=LIE_OK;
    for(i=0;i<n;++i) {
        p->requests[i]=requests[i].request;p->prompt_masks[i]=requests[i].mask;
        r=lie_stream_hold(p->requests[i].stream,e);if(r!=LIE_OK)break;p->request_retained|=1u<<i;
    }
    if(r==LIE_OK)r=prompt_sample(p,e);
    if(r!=LIE_OK && p->request_retained){p->request_status.phase=LIE_QREQUEST_FAILED;p->phase=LIE_QCOL_FAILED;}return r;
}
static lie_status prompt_capture(lie_cuda_qwen_collective *p,lie_error *e) {
    uint32_t i=p->request_index,at=p->head_rows[0]+i;const lie_cuda_qwen_request *r=p->requests+i;
    if(!p->sample_valid || p->sampling_prompt!=i+1 || p->samples[at].slot!=r->slot)return fail(e,"Prompt sample has no current request");
    const int32_t first=p->sampling_tokens[at];const uint64_t position=p->sampling_positions[at];
    if(p->probabilities[r->slot]) {
        p->active_capture=p->logprob_slots[r->slot];
        TRY(lie_cuda_logprob_capture_begin(p->active_capture,p->prompt_logits[i],1,&first,&position,NULL,1,
            p->batch[p->batch[0].rows?0:1].flags[0],p->probabilities[r->slot],e));
    } else if(r->capture) {
        p->request_callback=1;lie_status capture=r->capture(r->user,p->prompt_logits[i],&first,&position,1,e);p->request_callback=0;TRY(capture);
        /* Original capture completes its HOST result before grammar/take.
         * A nonblocking C provider uses the existing completion for that
         * frontier; its context and masked row remain retained throughout. */
        lie_qcol_batch *b=p->batch+(p->batch[0].rows?0:1);
        cudaError_t ce=cudaMemcpyAsync(p->pinned.data,b->flags[0].data,4,cudaMemcpyDeviceToHost,p->stream);
        if(ce!=cudaSuccess){if(e)snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(ce));return LIE_BACKEND_FAILED;}
        TRY(lie_cuda_completion_arm(p->completion,&p->completion_ticket,e));
    }
    p->request_status.phase=LIE_QREQUEST_PROMPT_CAPTURE;return LIE_OK;
}
static lie_status prompt_take(lie_cuda_qwen_collective *p,uint64_t now,lie_error *e) {
    uint32_t i=p->request_index,at=p->head_rows[0]+i;const lie_cuda_qwen_request *r=p->requests+i;
    if(p->active_capture) {
        uint32_t ready;TRY(lie_cuda_logprob_capture_observe(p->active_capture,&ready,e));if(!ready)return LIE_OK;
        TRY(lie_cuda_logprob_capture_take(p->active_capture,e));p->active_capture=NULL;
    }
    if(p->completion_ticket.owner) {
        uint32_t done;TRY(lie_cuda_completion_observe(p->completion,p->completion_ticket,&done,e));if(!done)return LIE_OK;
        TRY(lie_cuda_completion_retire(p->completion,p->completion_ticket,e));p->completion_ticket=(lie_cuda_completion_ticket){0};
        if(*(const uint32_t *)p->pinned.data){if(e)snprintf(e->message,sizeof(e->message),"Prompt capture numerical validation failed");return LIE_BACKEND_FAILED;}
    }
    const int32_t first=p->sampling_tokens[at];
    /* _joined does not catch GrammarError around mask/advance in the retained
     * reference. Preserve this distinct prompt failure boundary. Decode's
     * caught reply-local failures below do not change the serial prompt rule. */
    if(p->grammars[r->slot])TRY(lie_grammar_constraint_advance(p->grammars[r->slot],&first,1,e));
    if(r->advance) {
        p->request_callback=1;lie_status advance=r->advance(r->user,&first,1,e);p->request_callback=0;TRY(advance);
    }
    TRY(lie_stream_start(r->stream,now,e));TRY(lie_stream_propose(r->stream,NULL,0,e));
    lie_stream_status state;TRY(lie_stream_snapshot(r->stream,&state,e));const int32_t *eos;uint32_t eos_n=ends(p,state,&eos);
    p->request_callback=1;lie_status take=lie_stream_take(r->stream,&first,1,eos,eos_n,now,e);p->request_callback=0;TRY(take);
    TRY(lie_stream_snapshot(r->stream,&state,e));
    if(state.done)p->request_status.done_mask|=1u<<r->slot;
    if(state.error)p->request_status.error_mask|=1u<<r->slot;
    if(state.draft && !state.done && state.count>1 && p->options.depth && p->sizes.slots.state.has_mtp) {
        TRY(lie_cuda_qwen_collective_initial_draft_begin(p,r->slot,first,state.count,p->request_confidence,e));
        ++p->request_status.draft_streams;p->request_status.phase=LIE_QREQUEST_PROMPT_DRAFT;return LIE_OK;
    }
    ++p->request_index;return prompt_sample(p,e);
}
static lie_status prompt_drafted(lie_cuda_qwen_collective *p,lie_error *e) {
    const lie_draft_chain_result *result;uint32_t n;TRY(lie_cuda_qwen_collective_draft_results(p,&result,&n,e));
    const lie_cuda_qwen_request *r=p->requests+p->request_index;
    if(n!=1 || result[0].slot!=r->slot)return fail(e,"Initial draft result has no current prompt");
    TRY(lie_stream_propose(r->stream,result[0].tokens,result[0].count,e));
    ++p->request_index;return prompt_sample(p,e);
}
static lie_status committed(lie_cuda_qwen_collective *p,lie_error *e) {
    if(!p->verify_valid)return fail(e,"Original request commit has no verified output");
    lie_cuda_qwen_collective_draft_request drafts[LIE_QCOL_SLOTS];uint32_t dn=0;
    for(uint32_t i=0;i<p->request_status.streams;++i) {
        const lie_cuda_qwen_request *r=p->requests+i;lie_qcol_segment seg=p->batch[0].segments[i];const lie_cuda_qwen_collective_verified *v=p->verified+i;
        const int32_t *inputs=(const int32_t *)p->batch[0].b.tensors[LIE_QWB_IDS_HOST].data+seg.at;
        TRY(lie_stream_commit(r->stream,inputs,v->kept,e));TRY(lie_stream_counted(r->stream,seg.rows,e));
        if(p->grammars[r->slot]) {
            lie_error grammar={0};lie_status advance=lie_grammar_constraint_advance(p->grammars[r->slot],v->tokens,v->kept,&grammar);
            if(advance!=LIE_OK){TRY(lie_stream_fail(r->stream,e));p->request_status.error_mask|=1u<<r->slot;}
        }
        if(r->advance){lie_error grammar={0};p->request_callback=1;lie_status advance=r->advance(r->user,v->tokens,v->kept,&grammar);p->request_callback=0;
            if(advance!=LIE_OK){TRY(lie_stream_fail(r->stream,e));p->request_status.error_mask|=1u<<r->slot;}}
        lie_stream_status s;TRY(lie_stream_snapshot(r->stream,&s,e));const int32_t *eos;uint32_t eos_n=ends(p,s,&eos),last=s.error || s.outputs+v->kept>=s.count;
        for(uint32_t j=0;j<eos_n;++j)last|=v->tokens[v->kept-1]==eos[j];
        /* Original clears drafts for eligible requests before testing room.
         * The proposal list of a completed request is never consumed again. */
        if(s.draft && !last){TRY(lie_stream_propose(r->stream,NULL,0,e));
            if(p->options.depth && p->draft_chain)drafts[dn++]=(lie_cuda_qwen_collective_draft_request){r->slot,s.count-s.outputs,r->copy_count,r->copy_tokens};}
    }
    p->request_status.draft_streams=dn;
    if(dn){p->request_status.phase=LIE_QREQUEST_DRAFT;TRY(lie_cuda_qwen_collective_draft_begin(p,drafts,dn,p->request_confidence,e));}
    else p->request_status.phase=LIE_QREQUEST_EMIT;
    return LIE_OK;
}
static lie_status drafted(lie_cuda_qwen_collective *p,lie_error *e) {
    const lie_draft_chain_result *results;uint32_t n;TRY(lie_cuda_qwen_collective_draft_results(p,&results,&n,e));
    for(uint32_t j=0;j<n;++j) {
        lie_stream *stream=NULL;for(uint32_t i=0;i<p->request_status.streams;++i)if(p->requests[i].slot==results[j].slot)stream=p->requests[i].stream;
        if(!stream)return fail(e,"Draft result has no original request");
        TRY(lie_stream_propose(stream,results[j].tokens,results[j].count,e));
    }
    p->request_status.phase=LIE_QREQUEST_EMIT;return LIE_OK;
}
static lie_status emit(lie_cuda_qwen_collective *p,uint64_t now,lie_error *e) {
    for(uint32_t i=0;i<p->request_status.streams;++i) {
        lie_stream_status s;lie_stream *stream=p->requests[i].stream;TRY(lie_stream_snapshot(stream,&s,e));
        if(!s.error){const int32_t *eos;uint32_t eos_n=ends(p,s,&eos);const lie_cuda_qwen_collective_verified *v=p->verified+i;
            p->request_callback=1;lie_status r=lie_stream_take(stream,v->tokens,v->kept,eos,eos_n,now,e);p->request_callback=0;TRY(r);}
        TRY(lie_stream_snapshot(stream,&s,e));if(s.done)p->request_status.done_mask|=1u<<p->requests[i].slot;
        if(s.error)p->request_status.error_mask|=1u<<p->requests[i].slot;
    }
    TRY(lie_qcol_requests_release(p,e));p->request_status.phase=LIE_QREQUEST_DONE;return LIE_OK;
}
lie_status lie_cuda_qwen_requests_step(lie_cuda_qwen_collective *p,uint64_t now,uint32_t *ready,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));if(!loan(p,ready,4,4))return fail(e,"Invalid original request readiness result");
    if(p->request_status.phase==LIE_QREQUEST_DONE){*ready=1;return LIE_OK;}
    if(!lie_qcol_request_active(p))return fail(e,"No original request completion is active");
    lie_status r=LIE_OK;
    if(p->request_status.phase==LIE_QREQUEST_CAPTURE)r=decode_capture_step(p,e);
    else if(p->request_status.phase==LIE_QREQUEST_PROMPT_MASK) {
        uint32_t slot=p->requests[p->request_index].slot,submitted=0;
        r=lie_cuda_grammar_mask_observe(p->grammar_masks[slot],&submitted,e);
        if(r==LIE_OK && submitted){r=lie_qcol_prompt_sample(p,p->prompt_logits[p->request_index],e);if(r==LIE_OK)p->request_status.phase=LIE_QREQUEST_PROMPT_SAMPLE;}
    }
    else if(p->request_status.phase==LIE_QREQUEST_PROMPT_SAMPLE){if(p->phase!=LIE_QCOL_IDLE)r=lie_cuda_qwen_collective_step(p,e);else r=prompt_capture(p,e);}
    else if(p->request_status.phase==LIE_QREQUEST_PROMPT_CAPTURE)r=prompt_take(p,now,e);
    else if(p->request_status.phase==LIE_QREQUEST_PROMPT_DRAFT){if(p->phase!=LIE_QCOL_IDLE)r=lie_cuda_qwen_collective_step(p,e);else r=prompt_drafted(p,e);}
    else if(p->request_status.phase==LIE_QREQUEST_COMMIT){if(p->phase!=LIE_QCOL_IDLE)r=lie_cuda_qwen_collective_step(p,e);else r=committed(p,e);}
    else if(p->request_status.phase==LIE_QREQUEST_DRAFT){if(p->phase!=LIE_QCOL_IDLE)r=lie_cuda_qwen_collective_step(p,e);else r=drafted(p,e);}
    else if(p->request_status.phase==LIE_QREQUEST_EMIT)r=emit(p,now,e);
    else r=fail(e,"Original request completion is poisoned");
    if(r!=LIE_OK){p->request_status.phase=LIE_QREQUEST_FAILED;p->phase=LIE_QCOL_FAILED;return r;}
    *ready=p->request_status.phase==LIE_QREQUEST_DONE;return LIE_OK;
}
lie_status lie_cuda_qwen_requests_snapshot(lie_cuda_qwen_collective *p,lie_cuda_qwen_request_status *out,lie_error *e) {
    TRY(lie_qcol_owner(p,1,e));if(!loan(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_request_status)))return fail(e,"Invalid original request status result");*out=p->request_status;return LIE_OK;
}
