/* SPDX-License-Identifier: MIT */
#include "cuda_qwen_cycle_internal.h"
#include "lie/cuda_qwen_cycle.h"
#include <stdio.h>
lie_status lie_qwen_cycle_plan_reserved(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,uint32_t reserve,
                               lie_cuda_gdn_cycle_sizes *z,lie_pending_rows_options *p,lie_error *e) {
    lie_cuda_qwen_state_sizes state;
    lie_status r=lie_cuda_qwen_state_plan_reserved(c,o,reserve,&state,e);if(r!=LIE_OK)return r;
    if(!state.linear_layers || !z || !p) {
        if(e)snprintf(e->message,sizeof(e->message),"Original decode cycle requires linear layers");
        return LIE_INVALID;
    }
    *p=(lie_pending_rows_options){1,o->max_rows,state.linear_layers,SIZE_MAX};
    return lie_cuda_gdn_cycle_plan(p,c->key_heads,c->value_heads,z,e);
}
static lie_status plan(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,uint32_t reserve,uint32_t dynamic,
                                   lie_cuda_qwen_state_sizes *out,lie_error *e) {
    if(!out)return LIE_INVALID;
    lie_cuda_qwen_state_sizes s;lie_cuda_gdn_cycle_sizes z;lie_pending_rows_options p;
    lie_status r=lie_qwen_cycle_plan_reserved(c,o,reserve,&z,&p,e);if(r!=LIE_OK)return r;
    r=dynamic?lie_cuda_qwen_state_plan_dynamic_reserved(c,o,reserve,&s,e):lie_cuda_qwen_state_plan_reserved(c,o,reserve,&s,e);if(r!=LIE_OK)return r;
    /* Separate cudaMalloc arena, alignment of its final immutable zero status. */
    uint64_t device=((z.device_bytes+3u)&~UINT64_C(3))+4u;
    uint64_t metadata=z.metadata_bytes+sizeof(lie_qwen_state_cycle);
    if(s.device_bytes>SIZE_MAX-device || s.pinned_bytes>SIZE_MAX-z.pinned_bytes ||
       s.metadata_bytes>SIZE_MAX-metadata)return LIE_RESOURCE_LIMIT;
    s.device_bytes+=device;s.pinned_bytes+=z.pinned_bytes;s.metadata_bytes+=metadata;
    *out=s;return LIE_OK;
}
lie_status lie_cuda_qwen_cycle_plan_reserved(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,uint32_t reserve,lie_cuda_qwen_state_sizes *out,lie_error *e) { return plan(c,o,reserve,0,out,e); }
lie_status lie_cuda_qwen_cycle_plan_dynamic_reserved(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,uint32_t reserve,lie_cuda_qwen_state_sizes *out,lie_error *e) { return plan(c,o,reserve,1,out,e); }
lie_status lie_qwen_cycle_plan(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,
    lie_cuda_gdn_cycle_sizes *z,lie_pending_rows_options *p,lie_error *e) {
    return lie_qwen_cycle_plan_reserved(c,o,0,z,p,e);
}
lie_status lie_cuda_qwen_cycle_plan(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,
    lie_cuda_qwen_state_sizes *out,lie_error *e) {
    return lie_cuda_qwen_cycle_plan_reserved(c,o,0,out,e);
}
