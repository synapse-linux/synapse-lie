/* SPDX-License-Identifier: MIT */
#include "cuda_attn_internal.h"
#include "cuda_output_projection.h"

lie_status lie_cuda_attn_block_multi_storage_enqueue_summed(const lie_cuda_attn_block_args *a,const lie_cuda_attn_multi_storage_binding *b,
    lie_cuda_span guard,lie_error *e) {
    lie_status st=lie_cuda_attn_block_multi_storage_validate(a,b,guard,e);if(st!=LIE_OK)return st;
    lie_cuda_qmm_sizes sizes;st=lie_cuda_output_plan(&a->output,&sizes,e);if(st!=LIE_OK)return st;
    lie_cuda_attn_multi_args m;lie_cuda_attn_multi_storage s;lie_cuda_attn_block_multi_storage_build(a,b,&m,&s);
    st=guard.data?lie_cuda_qmm_guarded_enqueue_summed(&a->input,guard,e):lie_cuda_qmm_enqueue_summed(&a->input,e);
    if(st!=LIE_OK)return st;
    st=guard.data?lie_cuda_attn_multi_storage_guard_enqueue(&s,guard,e):lie_cuda_attn_multi_storage_enqueue(&s,e);
    if(st!=LIE_OK)return st;
    st=lie_cuda_attn_gate_enqueue(&a->gate,e);if(st!=LIE_OK)return st;
    st=a->output.output_f32?lie_cuda_qmm_partials_guard_enqueue(&a->output,sizes.split_k,a->gate.status,e):
        lie_cuda_qmm_guarded_enqueue_summed(&a->output,a->gate.status,e);
    if(st!=LIE_OK)return st;
    return lie_cuda_attn_block_check(a,e);
}
