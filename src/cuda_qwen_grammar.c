/* SPDX-License-Identifier: MIT */
/* Original MultiDecoder Constraint windows/masks, shared C17 core binding. */
#include "cuda_qwen_collective_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return r;
}
static int overlap(const void *a,size_t n,const void *b,size_t m) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return x<=y?y-x<n:x-y<m;
}
static int output(lie_cuda_qwen_collective *p,const void *v,size_t n,size_t align) {
    uintptr_t x=(uintptr_t)v;return v && x%align==0 && n<=UINTPTR_MAX-x && !overlap(v,n,p,sizeof(*p));
}
static lie_cuda_span guard(lie_cuda_qwen_collective *p) {
    return lie_qcol_slice(p->batch[p->batch[0].rows?0:1].flags[0],0,4);
}
static lie_status counts(lie_cuda_qwen_grammar_resources *s,const lie_cuda_grammar_mask_status *m,lie_error *e) {
#define ADD(field) do {if(m->field>UINT64_MAX-s->field)return fail(e,LIE_RESOURCE_LIMIT,"Original grammar counters overflow");s->field+=m->field;} while(0)
    ADD(calls);ADD(skipped);ADD(kernel_submissions);ADD(device_copy_submissions);ADD(host_frontiers);ADD(completed_masks);
#undef ADD
    return LIE_OK;
}
lie_status lie_qcol_grammar_unbind(lie_cuda_qwen_collective *p,uint32_t slot,lie_error *e) {
    uint32_t bit=1u<<slot;
    if(p->grammar_masks[slot]) {
        lie_cuda_grammar_mask_status state;TRY(lie_cuda_grammar_mask_snapshot(p->grammar_masks[slot],&state,e));
        lie_cuda_qwen_grammar_resources retired=p->grammar_retired;TRY(counts(&retired,&state,e));
        TRY(lie_cuda_grammar_mask_close(p->grammar_masks+slot,e));p->grammar_retired=retired;
        lie_cuda_grammar_mask_sizes z=p->grammar_sizes[slot];
        p->sizes.device_bytes-=z.device_bytes;p->sizes.pinned_bytes-=z.pinned_bytes;p->sizes.metadata_bytes-=z.metadata_bytes;
        p->grammar_sizes[slot]=(lie_cuda_grammar_mask_sizes){0};
    }
    if(p->grammar_stream_retained&bit){TRY(lie_stream_release(p->grammar_streams[slot],e));p->grammar_stream_retained&=~bit;}
    if(p->grammar_retained&bit){TRY(lie_grammar_constraint_release(p->grammars[slot],e));p->grammar_retained&=~bit;}
    if(p->grammar_owned&bit) {
        lie_grammar_constraint_status g;TRY(lie_grammar_constraint_snapshot(p->grammars[slot],&g,e));
        TRY(lie_grammar_constraint_close(p->grammars+slot,e));p->sizes.metadata_bytes-=g.metadata_bytes;p->grammar_owned&=~bit;
    }
    p->grammar_streams[slot]=NULL;p->grammars[slot]=NULL;p->grammar_windows[slot]=(lie_grammar_constraint_window){0};
    p->grammar_pending&=~bit;p->grammar_prepared&=~bit;return LIE_OK;
}
lie_status lie_qcol_grammars_close(lie_cuda_qwen_collective *p,lie_error *e) {
    /* Parent producers retire their OWN tickets first. Abort drains only this
     * queue and retires only a mask's transfer ticket, never the parent's. */
    for(uint32_t slot=0;slot<p->options.slots;++slot) {
        if(p->grammar_masks[slot])TRY(lie_cuda_grammar_mask_abort(p->grammar_masks[slot],e));
        TRY(lie_qcol_grammar_unbind(p,slot,e));
    }
    if(p->grammar_compiler) {
        size_t bytes=lie_grammar_constraint_compiler_storage();TRY(lie_grammar_constraint_compiler_close(&p->grammar_compiler,e));p->sizes.metadata_bytes-=bytes;
    }
    if(p->grammar_tokenizer_info){p->sizes.metadata_bytes-=p->grammar_compiler_options.tokenizer_info_bytes;free(p->grammar_tokenizer_info);p->grammar_tokenizer_info=NULL;}
    p->grammar_compiler_options=(lie_grammar_constraint_compiler_options){0};
    return LIE_OK;
}
lie_status lie_cuda_qwen_requests_grammar_bind(lie_cuda_qwen_collective *p,uint32_t slot,lie_stream *stream,lie_grammar_constraint *g,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    if(slot>=p->options.slots || p->phase!=LIE_QCOL_IDLE || lie_qcol_request_active(p) || p->warm_active || p->grammar_pending)
        return fail(e,LIE_INVALID,"Original grammar binding requires exclusive request admission");
    lie_qwen_request_slot_status request;TRY(lie_qwen_request_policy_slot(p->policy,slot,&request,e));
    if(!g) {
        if(stream)return fail(e,LIE_INVALID,"Unbound grammar cannot retain a Stream");
        if(request.phase==LIE_QWEN_REQUEST_SLOT_LIVE && !request.done)return fail(e,LIE_INVALID,"A live original grammar remains bound through request completion");
        return lie_qcol_grammar_unbind(p,slot,e);
    }
    if(request.phase!=LIE_QWEN_REQUEST_SLOT_RESERVED &&
       !(request.phase==LIE_QWEN_REQUEST_SLOT_FILLING && p->positions[slot]==p->cached[slot]))
        return fail(e,LIE_INVALID,"Original grammar binding requires an admitted unused request");
    if(p->probabilities[slot])return fail(e,LIE_INVALID,"Original structured output cannot be combined with logprobs");
    if(p->grammars[slot] || p->grammar_masks[slot])return fail(e,LIE_INVALID,"Original grammar binding requires explicit unbind before replacement");
    lie_grammar_constraint_status gs;lie_stream_status ss;TRY(lie_grammar_constraint_snapshot(g,&gs,e));TRY(lie_stream_snapshot(stream,&ss,e));
    if(gs.failed || gs.vocabulary!=p->c->vocab || gs.maximum_rows<p->options.depth+1 || gs.windows || gs.advanced_tokens ||
       ss.vocabulary!=p->c->vocab || ss.depth!=p->options.depth || ss.prompt_rows!=p->prompt_rows[slot] ||
       ss.count>p->output_limits[slot] || ss.started || ss.outputs || ss.done)
        return fail(e,LIE_INVALID,"Original grammar differs from the fresh request/model window");
    for(uint32_t i=0;i<p->options.slots;++i)if(p->grammars[i]==g || p->grammar_streams[i]==stream)
        return fail(e,LIE_INVALID,"Mutable original grammar and Stream must belong to one physical slot");
    lie_cuda_grammar_mask_options o={.abi_version=1,.struct_bytes=sizeof(o),.vocabulary=p->c->vocab,
        .maximum_rows=p->options.depth+1,.maximum_columns=p->c->vocab,
        .device_budget_bytes=p->options.device_budget_bytes-p->sizes.device_bytes,
        .pinned_budget_bytes=p->options.pinned_budget_bytes-p->sizes.pinned_bytes,
        .metadata_budget_bytes=p->options.metadata_budget_bytes-p->sizes.metadata_bytes};
    lie_cuda_grammar_mask_sizes z;TRY(lie_cuda_grammar_mask_plan(&o,&z,e));
    uint32_t bit=1u<<slot;TRY(lie_grammar_constraint_hold(g,e));p->grammars[slot]=g;p->grammar_retained|=bit;
    lie_status r=lie_stream_hold(stream,e);
    if(r==LIE_OK) {
        p->grammar_streams[slot]=stream;p->grammar_stream_retained|=bit;
        r=lie_cuda_grammar_mask_create(p->memory,p->completion,&o,p->grammar_masks+slot,e);
    }
    if(p->grammar_masks[slot]) {
        /* A partial owner retains its entire admitted reservation, while its
         * snapshot separately reports actual successful allocation handles. */
        p->grammar_sizes[slot]=z;p->sizes.device_bytes+=z.device_bytes;p->sizes.pinned_bytes+=z.pinned_bytes;p->sizes.metadata_bytes+=z.metadata_bytes;
        uint64_t device=0,pinned=0,metadata=0;
        for(uint32_t i=0;i<p->options.slots;++i){device+=p->grammar_sizes[i].device_bytes;pinned+=p->grammar_sizes[i].pinned_bytes;metadata+=p->grammar_sizes[i].metadata_bytes;}
        if(device>p->grammar_retired.peak_mask_device_bytes)p->grammar_retired.peak_mask_device_bytes=device;
        if(pinned>p->grammar_retired.peak_mask_pinned_bytes)p->grammar_retired.peak_mask_pinned_bytes=pinned;
        if(metadata>p->grammar_retired.peak_mask_metadata_bytes)p->grammar_retired.peak_mask_metadata_bytes=metadata;
    }
    if(r!=LIE_OK) {
        if(p->grammar_masks[slot])p->phase=LIE_QCOL_FAILED;
        else {lie_error cleanup={0};lie_status c=lie_qcol_grammar_unbind(p,slot,&cleanup);
            if(c!=LIE_OK){p->phase=LIE_QCOL_FAILED;if(e)*e=cleanup;return c;}}
    }
    return r;
}
lie_status lie_cuda_qwen_requests_grammar_configure(lie_cuda_qwen_collective *p,const lie_grammar_constraint_compiler_options *o,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    if(p->phase!=LIE_QCOL_IDLE || lie_qcol_request_active(p) || p->warm_active || p->grammar_pending ||
       !output(p,o,sizeof(*o),_Alignof(lie_grammar_constraint_compiler_options)) || o->abi_version!=1 || o->struct_bytes!=sizeof(*o) ||
       o->vocabulary!=p->c->vocab || !o->tokenizer_info_bytes || !o->maximum_spec_bytes ||
       !output(p,o->tokenizer_info_json,o->tokenizer_info_bytes,1) || memchr(o->tokenizer_info_json,0,o->tokenizer_info_bytes))
        return fail(e,LIE_INVALID,"Invalid original model grammar compiler configuration");
    if(p->grammar_tokenizer_info) {
        if(o->tokenizer_info_bytes!=p->grammar_compiler_options.tokenizer_info_bytes ||
           o->maximum_spec_bytes!=p->grammar_compiler_options.maximum_spec_bytes ||
           memcmp(o->tokenizer_info_json,p->grammar_tokenizer_info,o->tokenizer_info_bytes))
            return fail(e,LIE_INVALID,"Original model grammar configuration is immutable once retained");
        return LIE_OK;
    }
    size_t bytes=lie_grammar_constraint_compiler_storage();uint64_t available=p->options.metadata_budget_bytes-p->sizes.metadata_bytes;
    if(o->metadata_budget_bytes>available || o->tokenizer_info_bytes>o->metadata_budget_bytes || bytes>o->metadata_budget_bytes-o->tokenizer_info_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Original grammar compiler configuration exceeds the shared metadata budget");
    char *data=malloc(o->tokenizer_info_bytes);if(!data)return fail(e,LIE_RESOURCE_LIMIT,"Original model TokenizerInfo allocation failed");
    memcpy(data,o->tokenizer_info_json,o->tokenizer_info_bytes);p->grammar_tokenizer_info=data;p->grammar_compiler_options=*o;
    p->grammar_compiler_options.tokenizer_info_json=data;p->sizes.metadata_bytes+=o->tokenizer_info_bytes;return LIE_OK;
}
static lie_status compiler_prepare(lie_cuda_qwen_collective *p,lie_error *e) {
    if(!p->grammar_compiler) {
        lie_grammar_constraint_compiler_options o=p->grammar_compiler_options;
        o.metadata_budget_bytes=p->options.metadata_budget_bytes-p->sizes.metadata_bytes;
        TRY(lie_grammar_constraint_compiler_create(&o,&p->grammar_compiler,e));p->sizes.metadata_bytes+=lie_grammar_constraint_compiler_storage();
    }
    TRY(lie_grammar_constraint_compiler_stops(p->grammar_compiler,(const int32_t *)p->c->eos,p->c->eos_count,e));
    return LIE_OK;
}
lie_status lie_cuda_qwen_requests_grammar_validate_spec(lie_cuda_qwen_collective *p,const lie_grammar_spec *spec,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    if(p->phase!=LIE_QCOL_IDLE || lie_qcol_request_active(p) || p->warm_active || p->grammar_pending || !p->grammar_tokenizer_info)
        return fail(e,LIE_INVALID,"Original grammar refusal requires configured exclusive admission");
    TRY(compiler_prepare(p,e));
    return lie_grammar_constraint_compiler_validate_spec(p->grammar_compiler,spec,e);
}
lie_status lie_cuda_qwen_requests_grammar_create(lie_cuda_qwen_collective *p,uint32_t slot,lie_stream *stream,
    const lie_grammar_spec *spec,int32_t think_end,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    if(slot>=p->options.slots || p->phase!=LIE_QCOL_IDLE || lie_qcol_request_active(p) || p->warm_active || p->grammar_pending ||
       !p->grammar_tokenizer_info || p->grammars[slot] || think_end< -1)
        return fail(e,LIE_INVALID,"Fresh original reply grammar requires configured exclusive admission");
    TRY(compiler_prepare(p,e));
    lie_grammar_constraint_options o={1,sizeof(o),p->options.depth+1,think_end,(size_t)(p->options.metadata_budget_bytes-p->sizes.metadata_bytes)};
    size_t bytes;TRY(lie_grammar_constraint_plan(&o,p->c->vocab,&bytes,e));
    lie_grammar_constraint *g=NULL;TRY(lie_grammar_constraint_create(p->grammar_compiler,spec,&o,&g,e));p->sizes.metadata_bytes+=bytes;
    lie_status r=lie_cuda_qwen_requests_grammar_bind(p,slot,stream,g,e);
    if(p->grammars[slot]==g)p->grammar_owned|=1u<<slot;
    else {
        lie_error cleanup={0};lie_status closed=lie_grammar_constraint_close(&g,&cleanup);
        if(closed!=LIE_OK){p->grammars[slot]=g;p->grammar_owned|=1u<<slot;p->phase=LIE_QCOL_FAILED;if(e)*e=cleanup;return closed;}
        p->sizes.metadata_bytes-=bytes;
    }
    return r;
}
lie_status lie_qcol_grammar_validate_request(lie_cuda_qwen_collective *p,uint32_t slot,lie_stream *stream,uint32_t legacy,lie_error *e) {
    if(!p->grammars[slot])return LIE_OK;
    if(p->grammar_streams[slot]!=stream || legacy || !p->grammar_masks[slot])
        return fail(e,LIE_INVALID,"Concrete original grammar cannot differ from its Stream or coexist with a legacy hook");
    return LIE_OK;
}
lie_status lie_cuda_qwen_requests_window_prepare(lie_cuda_qwen_collective *p,uint32_t slot,lie_stream *stream,
    lie_cuda_qwen_collective_window *out,uint32_t *failed,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    if(slot>=p->options.slots || p->phase!=LIE_QCOL_IDLE || lie_qcol_request_active(p) || p->grammar_pending ||
       !output(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_collective_window)) || !output(p,failed,4,4) || overlap(out,sizeof(*out),failed,4))
        return fail(e,LIE_INVALID,"Original request window requires idle pre-forward preparation");
    TRY(lie_qcol_grammar_validate_request(p,slot,stream,0,e));
    lie_qwen_request_slot_status request;TRY(lie_qwen_request_policy_slot(p->policy,slot,&request,e));
    lie_stream_status ss;TRY(lie_stream_snapshot(stream,&ss,e));
    if(request.phase!=LIE_QWEN_REQUEST_SLOT_LIVE || request.done || request.waiting || ss.done || !ss.started || !ss.outputs ||
       ss.vocabulary!=p->c->vocab || ss.depth!=p->options.depth || ss.prompt_rows!=p->prompt_rows[slot])
        return fail(e,LIE_INVALID,"Original decode window differs from its live request");
    uint32_t bit=1u<<slot;
    if(p->grammars[slot]) {
        lie_grammar_constraint_window w;uint32_t rejected;TRY(lie_grammar_constraint_stream_prepare(p->grammars[slot],stream,&w,&rejected,e));
        if(rejected) {
            /* Original round catches GrammarError here and removes held[sid].
             * No forward/State commit or emission belongs to this request. */
            p->grammar_prepared&=~bit;
            lie_status r=lie_qcol_replay_drop(p,slot,e);
            if(r==LIE_OK)r=lie_pending_rows_remove(p->view.gdn.core,slot+1,1,e);
            if(r==LIE_OK)r=lie_pending_rows_add(p->view.gdn.core,slot+1,e);
            if(r==LIE_OK){p->pending_kept[slot]=0;request.done=1;r=lie_qwen_request_policy_set_slot(p->policy,slot,&request,e);}
            if(r!=LIE_OK){p->phase=LIE_QCOL_FAILED;return r;}
            *out=(lie_cuda_qwen_collective_window){0};*failed=1;return LIE_OK;
        }
        p->grammar_windows[slot]=w;p->grammar_prepared|=bit;
        *out=(lie_cuda_qwen_collective_window){slot,0,w.rows,1,w.tokens};
    } else {
        const int32_t *tokens;uint32_t n;TRY(lie_stream_window(stream,&tokens,&n,e));
        *out=(lie_cuda_qwen_collective_window){slot,0,n,1,tokens};
    }
    *failed=0;return LIE_OK;
}
lie_status lie_qcol_grammar_validate_forward(lie_cuda_qwen_collective *p,const lie_cuda_qwen_collective_window *w,lie_error *e) {
    if(w->prefill || !p->grammars[w->slot])return LIE_OK;
    lie_grammar_constraint_window *g=p->grammar_windows+w->slot;
    if(!(p->grammar_prepared&(1u<<w->slot)) || w->logits!=1 || w->rows!=g->rows || w->tokens!=g->tokens)
        return fail(e,LIE_INVALID,"Bound original grammar requires its exact prepared decode window before forward");
    TRY(lie_grammar_constraint_window_validate(p->grammars[w->slot],g,e));
    const int32_t *tokens;uint32_t n;TRY(lie_stream_window(p->grammar_streams[w->slot],&tokens,&n,e));
    if(n!=g->rows || memcmp(tokens,g->tokens,(size_t)n*4))return fail(e,LIE_INVALID,"Prepared grammar window differs from current Stream proposals");
    return LIE_OK;
}
lie_status lie_qcol_grammar_step(lie_cuda_qwen_collective *p,lie_error *e) {
    lie_qcol_batch *b=p->batch;
    while(p->grammar_index<b->count) {
        lie_qcol_segment s=b->segments[p->grammar_index];uint32_t bit=1u<<s.slot;
        if(!p->grammars[s.slot]){++p->grammar_index;continue;}
        if(!(p->grammar_pending&bit)) {
            TRY(lie_grammar_constraint_window_validate(p->grammars[s.slot],p->grammar_windows+s.slot,e));
            lie_cuda_span logits=lie_qcol_slice(b->b.tensors[LIE_QWB_LOGITS],(uint64_t)s.at*p->c->vocab*2,(uint64_t)s.rows*p->c->vocab*2);
            /* Mark before begin: partial runtime failure must retain the owner. */
            p->grammar_pending|=bit;
            TRY(lie_cuda_grammar_mask_begin(p->grammar_masks[s.slot],logits,p->c->vocab,0,p->grammar_windows+s.slot,guard(p),e));
        }
        uint32_t submitted;TRY(lie_cuda_grammar_mask_observe(p->grammar_masks[s.slot],&submitted,e));
        if(!submitted)return LIE_OK;
        ++p->grammar_index;
    }
    /* Every mask tail is now ordered on the original inference queue. The
     * parent's actual sampler owns the covering frontier, with no extra event. */
    return lie_qcol_sample_submit(p,e);
}
lie_status lie_qcol_grammar_prompt_begin(lie_cuda_qwen_collective *p,uint32_t slot,lie_cuda_span logits,lie_error *e) {
    const int32_t root=0,parent=-1;
    TRY(lie_grammar_constraint_prepare(p->grammars[slot],&root,&parent,1,p->grammar_windows+slot,e));
    p->grammar_pending|=1u<<slot;
    return lie_cuda_grammar_mask_begin(p->grammar_masks[slot],logits,p->c->vocab,0,p->grammar_windows+slot,guard(p),e);
}
lie_status lie_qcol_grammar_retire(lie_cuda_qwen_collective *p,uint32_t slot,lie_error *e) {
    uint32_t bit=1u<<slot;
    if(p->grammar_pending&bit){TRY(lie_cuda_grammar_mask_take(p->grammar_masks[slot],e));p->grammar_pending&=~bit;}
    p->grammar_prepared&=~bit;return LIE_OK;
}
lie_status lie_cuda_qwen_requests_grammar_resources(lie_cuda_qwen_collective *p,lie_cuda_qwen_grammar_resources *out,lie_error *e) {
    TRY(lie_qcol_owner(p,1,e));
    if(!output(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_grammar_resources)))return fail(e,LIE_INVALID,"Invalid original grammar resource destination");
    lie_cuda_qwen_grammar_resources r=p->grammar_retired;
    for(uint32_t slot=0;slot<p->options.slots;++slot) {
        if(p->grammars[slot]) {
            lie_grammar_constraint_status g;TRY(lie_grammar_constraint_snapshot(p->grammars[slot],&g,e));++r.bindings;
            if(g.metadata_bytes>UINT64_MAX-r.borrowed_grammar_metadata_bytes || g.compiled_grammar_estimated_bytes>UINT64_MAX-r.compiled_grammar_estimated_bytes)
                return fail(e,LIE_RESOURCE_LIMIT,"Original grammar resource accounting overflow");
            if(p->grammar_owned&(1u<<slot))r.owned_grammar_metadata_bytes+=g.metadata_bytes;
            else r.borrowed_grammar_metadata_bytes+=g.metadata_bytes;
            r.compiled_grammar_estimated_bytes+=g.compiled_grammar_estimated_bytes;
        }
        if(p->grammar_masks[slot]) {
            lie_cuda_grammar_mask_sizes z=p->grammar_sizes[slot];lie_cuda_grammar_mask_status m;
            TRY(lie_cuda_grammar_mask_snapshot(p->grammar_masks[slot],&m,e));++r.owners;r.incomplete_owners+=!m.allocator_pinned || !m.device_bytes_allocated || !m.pinned_bytes_allocated;
            r.device_bytes+=z.device_bytes;r.pinned_bytes+=z.pinned_bytes;r.metadata_bytes+=z.metadata_bytes;
            r.device_bytes_allocated+=m.device_bytes_allocated;r.pinned_bytes_allocated+=m.pinned_bytes_allocated;
            TRY(counts(&r,&m,e));
        }
        r.pending_masks+=(p->grammar_pending>>slot)&1;
    }
    if(p->grammar_tokenizer_info)r.tokenizer_info_bytes=p->grammar_compiler_options.tokenizer_info_bytes;
    if(p->grammar_compiler) {
        lie_grammar_constraint_compiler_status c;TRY(lie_grammar_constraint_compiler_snapshot(p->grammar_compiler,&c,e));
        r.compiler_metadata_bytes=c.metadata_bytes;r.compiler_cache_estimated_bytes=c.cache_estimated_bytes;
    }
    r.metadata_bytes+=r.owned_grammar_metadata_bytes+r.compiler_metadata_bytes+r.tokenizer_info_bytes;
    /* External XGrammar tokenizer/cache/matcher exact bytes remain unknown,
     * independently of complete first-party private reservation reporting. */
    *out=r;return LIE_OK;
}
