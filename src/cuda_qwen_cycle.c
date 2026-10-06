/* SPDX-License-Identifier: MIT */
/* Original pending-fold/model-state coupling; no CPU numerical forward. */
#include "cuda_qwen_cycle_internal.h"
#include "lie/cuda_qwen_cycle.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static lie_status fail(lie_error *e,lie_status r,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return r;
}
static lie_status result(lie_cuda_qwen_state *s,cudaError_t ce,lie_error *e) {
    if(ce==cudaSuccess)return LIE_OK;
    s->status.phase=LIE_QWEN_STATE_FAILED;
    return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(ce));
}
static lie_status check(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,lie_error *e) {
    lie_cuda_qwen_state_status st;lie_status r=lie_cuda_qwen_state_snapshot(s,&st,e);if(r!=LIE_OK)return r;
    if(t.owner!=s || !t.generation || t.generation!=st.generation)return fail(e,LIE_INVALID,"Inactive original model cycle ticket");
    if(st.phase==LIE_QWEN_STATE_FAILED)return fail(e,LIE_BACKEND_FAILED,"Original model state is poisoned");
    return LIE_OK;
}
static lie_status create(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,uint32_t reserve,uint32_t dynamic,lie_cuda_memory *memory,
                                     lie_cuda_qwen_state **out,lie_error *e) {
    if(!out || *out)return fail(e,LIE_INVALID,"Invalid original model state destination");
    lie_cuda_qwen_state_sizes total;lie_cuda_gdn_cycle_sizes z;lie_pending_rows_options p;
    lie_status r=dynamic?lie_cuda_qwen_cycle_plan_dynamic_reserved(c,o,reserve,&total,e):lie_cuda_qwen_cycle_plan_reserved(c,o,reserve,&total,e);if(r!=LIE_OK)return r;
    if(total.device_bytes>o->device_budget_bytes || total.pinned_bytes>o->pinned_budget_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Original model cycle exceeds state budget");
    r=lie_qwen_cycle_plan_reserved(c,o,reserve,&z,&p,e);if(r!=LIE_OK)return r;
    r=memory?lie_cuda_qwen_state_create_dynamic_shared_reserved(c,o,reserve,memory,out,e):
        dynamic?lie_cuda_qwen_state_create_dynamic_reserved(c,o,reserve,out,e):lie_cuda_qwen_state_create_reserved(c,o,reserve,out,e);if(r!=LIE_OK)return r;
    lie_cuda_qwen_state *s=*out;s->status.phase=LIE_QWEN_STATE_FAILED;
    s->cycle=calloc(1,sizeof(*s->cycle));if(!s->cycle)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original model cycle metadata");
    lie_qwen_state_cycle *x=s->cycle;x->sizes=z;x->layers=p.layers;x->mode=1;
    r=lie_pending_rows_create(&p,&x->core,e);if(r!=LIE_OK)return r;
    r=lie_pending_rows_add(x->core,1,e);if(r!=LIE_OK)return r;
    uint64_t at=(z.device_bytes+3u)&~UINT64_C(3);
    r=memory?lie_cuda_memory_allocate(memory,at+4u,&x->arena,e):result(s,cudaMalloc(&x->arena,(size_t)at+4u),e);if(r!=LIE_OK)return r;
    x->status=(lie_cuda_span){(char *)x->arena+at,4};
    r=result(s,cudaMemsetAsync(x->status.data,0,4,s->stream),e);if(r!=LIE_OK)return r;
    r=lie_cuda_gdn_cycle_create(x->core,c->key_heads,c->value_heads,(lie_cuda_span){x->arena,z.device_bytes},
        s->stream,z.metadata_bytes,z.pinned_bytes,&x->owner,e);if(r!=LIE_OK)return r;
    r=result(s,cudaStreamSynchronize(s->stream),e);if(r!=LIE_OK)return r;
    s->status.phase=LIE_QWEN_STATE_IDLE;return LIE_OK;
}
lie_status lie_cuda_qwen_cycle_create_reserved(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,uint32_t reserve,lie_cuda_qwen_state **out,lie_error *e) { return create(c,o,reserve,0,NULL,out,e); }
lie_status lie_cuda_qwen_cycle_create_dynamic_reserved(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,uint32_t reserve,lie_cuda_qwen_state **out,lie_error *e) { return create(c,o,reserve,1,NULL,out,e); }
lie_status lie_cuda_qwen_cycle_create_dynamic_shared_reserved(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,uint32_t reserve,lie_cuda_memory *memory,lie_cuda_qwen_state **out,lie_error *e) {
    if(!memory)return fail(e,LIE_INVALID,"Missing shared original CUDA allocator");
    return create(c,o,reserve,1,memory,out,e);
}
lie_status lie_cuda_qwen_cycle_create(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,
    lie_cuda_qwen_state **out,lie_error *e) {
    return lie_cuda_qwen_cycle_create_reserved(c,o,0,out,e);
}
lie_status lie_cuda_qwen_cycle_begin(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,uint32_t mode,uint32_t *selected,lie_error *e) {
    lie_status r=check(s,t,e);if(r!=LIE_OK)return r;
    if(!selected || mode>1 || s->status.phase!=LIE_QWEN_STATE_ACTIVE || s->status.holds)
        return fail(e,LIE_INVALID,"Cannot attach original model cycle");
    lie_qwen_state_cycle *x=s->cycle;if(!x){*selected=0;return LIE_OK;}
    if(x->attached)return fail(e,LIE_INVALID,"Original model cycle already attached");
    if(mode && x->decode_seen)return fail(e,LIE_INVALID,"Prefill after pending decode requires a mixed-round executor");
    if(mode){x->mode=1;x->attached=1;*selected=1;return LIE_OK;}
    if(!x->decode_seen)x->selected=s->status.current;
    uint32_t li=0;
    for(uint32_t i=0;i<s->config.layers;++i)if(s->config.layer_types[i]==LIE_QWEN_LINEAR) {
        x->convolution[li]=s->layer[i].convolution[x->selected];
        x->recurrent[li++]=s->layer[i].recurrent[x->selected];
    }
    lie_pending_rows_input input={1,s->status.rows};
    r=lie_pending_rows_begin(x->core,&input,1,&x->ticket,e);if(r!=LIE_OK)return r;
    x->mode=0;x->attached=1;x->decode_seen=1;
    lie_cuda_gdn_pending_state state={1,{x->convolution,(uint64_t)x->layers*sizeof(lie_cuda_span)},
        {x->recurrent,(uint64_t)x->layers*sizeof(lie_cuda_span)}};
    r=lie_cuda_gdn_cycle_begin(x->owner,x->ticket,(lie_cuda_span){&state,sizeof(state)},e);
    if(r!=LIE_OK){s->status.phase=LIE_QWEN_STATE_FAILED;return r;}
    *selected=1;return LIE_OK;
}
lie_status lie_cuda_qwen_cycle_layer(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,uint32_t li,
    const lie_cuda_gdn_cycle_weights *w,lie_cuda_gdn_round_args *out,lie_error *e) {
    lie_status r=check(s,t,e);if(r!=LIE_OK)return r;
    if(!s->cycle || !s->cycle->attached || s->cycle->mode || s->status.phase!=LIE_QWEN_STATE_ACTIVE)
        return fail(e,LIE_INVALID,"Original decode cycle is not active");
    return lie_cuda_gdn_cycle_layer(s->cycle->owner,s->cycle->ticket,li,w,out,e);
}
lie_status lie_qwen_cycle_binding(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,lie_cuda_gdn_cycle **out,lie_pending_rows_ticket *pending,lie_error *e) {
    lie_status r=check(s,t,e);if(r!=LIE_OK)return r;
    if(!out || !pending || !s->cycle || !s->cycle->attached || s->cycle->mode || s->status.phase!=LIE_QWEN_STATE_ACTIVE)
        return fail(e,LIE_INVALID,"Original decode cycle is not active");
    *out=s->cycle->owner;*pending=s->cycle->ticket;return LIE_OK;
}
lie_status lie_cuda_qwen_cycle_enqueue(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,uint32_t li,
    const lie_cuda_gdn_round_args *a,lie_cuda_span guard,lie_error *e) {
    lie_status r=check(s,t,e);if(r!=LIE_OK)return r;
    if(!s->cycle || !s->cycle->attached || s->cycle->mode || s->status.phase!=LIE_QWEN_STATE_ACTIVE)
        return fail(e,LIE_INVALID,"Original decode cycle is not active");
    r=lie_cuda_gdn_cycle_enqueue(s->cycle->owner,s->cycle->ticket,li,a,guard,e);
    if(r!=LIE_OK && r!=LIE_INVALID && r!=LIE_CANCELLED)s->status.phase=LIE_QWEN_STATE_FAILED;
    return r;
}
lie_status lie_cuda_qwen_cycle_snapshot(lie_cuda_qwen_state *s,lie_pending_rows_status *out,uint32_t *bank,lie_error *e) {
    lie_cuda_qwen_state_status st;lie_status r=lie_cuda_qwen_state_snapshot(s,&st,e);if(r!=LIE_OK)return r;
    if(!s->cycle || !out || !bank)return fail(e,LIE_INVALID,"Missing original cycle observation");
    r=lie_pending_rows_snapshot(s->cycle->core,out,e);if(r==LIE_OK)*bank=s->cycle->decode_seen?s->cycle->selected:st.current;
    return r;
}
lie_status lie_qwen_cycle_seal(lie_cuda_qwen_state *s,lie_cuda_span status,lie_error *e) {
    lie_qwen_state_cycle *x=s->cycle;if(!x || !x->attached || x->mode)return LIE_OK;
    lie_status r=lie_cuda_gdn_cycle_seal(x->owner,x->ticket,status,status.data?LIE_PENDING_EXECUTED:LIE_PENDING_UNCERTAIN,e);
    if(r!=LIE_OK)s->status.phase=LIE_QWEN_STATE_FAILED;
    return r;
}
lie_status lie_qwen_cycle_poll(lie_cuda_qwen_state *s,uint32_t *done,lie_error *e) {
    lie_qwen_state_cycle *x=s->cycle;
    if(!x || !x->attached || x->mode){*done=1;return LIE_OK;}
    int commit=s->status.phase==LIE_QWEN_STATE_COMMITTING;
    lie_status r=commit?lie_cuda_gdn_cycle_accept_poll(x->owner,x->ticket,done,e):lie_cuda_gdn_cycle_poll(x->owner,x->ticket,done,e);
    if(r!=LIE_OK){s->status.phase=LIE_QWEN_STATE_FAILED;return r;}
    if(commit && *done) {
        s->status.position+=s->status.rows;s->status.current^=1u;
        memcpy(s->history,s->candidate_history,sizeof(s->history));
        s->status.rows=0;s->status.phase=LIE_QWEN_STATE_IDLE;x->attached=0;
    }
    return LIE_OK;
}
lie_status lie_qwen_cycle_resolve(lie_cuda_qwen_state *s,uint32_t accept,uint32_t *async,lie_error *e) {
    *async=0;lie_qwen_state_cycle *x=s->cycle;if(!x)return LIE_OK;
    if(!x->attached)return accept?fail(e,LIE_INVALID,"Original graph did not attach its cycle"):LIE_OK;
    if(x->mode){x->attached=0;return LIE_OK;}
    lie_status r;
    if(!accept) {
        r=lie_cuda_gdn_cycle_discard(x->owner,x->ticket,e);if(r==LIE_OK)x->attached=0;
        return r;
    }
    int32_t keep=(int32_t)s->status.rows;lie_cuda_gdn_cycle_commit commit;
    r=lie_cuda_gdn_cycle_accept_begin(x->owner,x->ticket,&keep,1,&commit,e);if(r!=LIE_OK)return r;
    s->status.phase=LIE_QWEN_STATE_COMMITTING;*async=1;
    r=lie_cuda_gdn_cycle_accept_convolution(x->owner,x->ticket,e);
    /* PLE candidate windows/cache append already completed on this stream.
     * Their metadata/history/frontier publishes only after this event. The
     * qualified convolution is a bit-copy; immutable zero is its success
     * status, while actual CUDA errors are observed by the event query. */
    if(r==LIE_OK)r=lie_cuda_gdn_cycle_accept_seal(x->owner,x->ticket,x->status,e);
    if(r!=LIE_OK)s->status.phase=LIE_QWEN_STATE_FAILED;
    return r;
}
lie_status lie_qwen_cycle_close(lie_cuda_qwen_state *s,lie_error *e) {
    lie_qwen_state_cycle *x=s->cycle;if(!x)return LIE_OK;
    lie_status r=result(s,cudaStreamSynchronize(s->stream),e);if(r!=LIE_OK)return r;
    if(x->owner && x->attached && !x->mode) {
        lie_pending_rows_status st;r=lie_pending_rows_snapshot(x->core,&st,e);if(r!=LIE_OK)return r;
        uint32_t done=0;lie_error retired={0};
        if(st.phase==LIE_PENDING_ACTIVE) {
            r=lie_cuda_gdn_cycle_seal(x->owner,x->ticket,(lie_cuda_span){0},LIE_PENDING_UNCERTAIN,&retired);
            if(r==LIE_INVALID) {
                /* A rejected bind can leave the core ACTIVE while its device
                 * owner stayed IDLE, with no adopted ticket. The stream was
                 * drained above. Close that idle owner before retiring the
                 * orphaned metadata cohort as uncertain; never reuse it. */
                r=lie_cuda_gdn_cycle_close(&x->owner,&retired);
                if(r!=LIE_OK)return r;
                r=lie_pending_rows_seal(x->core,x->ticket,e);if(r!=LIE_OK)return r;
                r=lie_pending_rows_complete(x->core,x->ticket,LIE_PENDING_UNCERTAIN,&retired);
            }
            if(r!=LIE_OK && r!=LIE_BACKEND_FAILED)return r;
        }
        r=lie_pending_rows_snapshot(x->core,&st,e);if(r!=LIE_OK)return r;
        if(st.phase==LIE_PENDING_SEALED)r=lie_cuda_gdn_cycle_poll(x->owner,x->ticket,&done,&retired);
        else if(st.phase==LIE_PENDING_COMMITTING)r=lie_cuda_gdn_cycle_accept_poll(x->owner,x->ticket,&done,&retired);
        else r=LIE_OK;
        if(r!=LIE_OK && r!=LIE_BACKEND_FAILED)return r;
        r=lie_pending_rows_snapshot(x->core,&st,e);if(r!=LIE_OK)return r;
        if(st.phase==LIE_PENDING_READY){r=lie_cuda_gdn_cycle_discard(x->owner,x->ticket,e);if(r!=LIE_OK)return r;}
    }
    r=lie_cuda_gdn_cycle_close(&x->owner,e);if(r!=LIE_OK)return r;
    r=lie_pending_rows_close(&x->core,e);if(r!=LIE_OK)return r;
    if(x->arena) {
        uint64_t bytes=((x->sizes.device_bytes+3u)&~UINT64_C(3))+4u;
        r=s->memory?lie_cuda_memory_retire(s->memory,(lie_cache_buffer){x->arena,bytes},e):result(s,cudaFree(x->arena),e);
        if(r!=LIE_OK)return r;
        x->arena=NULL;
    }
    free(x);s->cycle=NULL;return LIE_OK;
}
