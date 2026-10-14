/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_ATTN_INTERNAL_H
#define LIE_CUDA_ATTN_INTERNAL_H
#include "lie/cuda_attn_block.h"
#ifdef __cplusplus
extern "C" {
#endif
void lie_cuda_attn_block_spans(const lie_cuda_attn_block_args *,lie_cuda_span [46],uint64_t [46]);
/* Validated block/binding only; derives common multi descriptors on the stack. */
void lie_cuda_attn_block_multi_build(const lie_cuda_attn_block_args *,const lie_cuda_attn_multi_binding *,lie_cuda_attn_multi_args *);
/* Numeric multi contracts are fully validated by the enclosing caller first. */
lie_status lie_cuda_attn_block_storage_base_validate(const lie_cuda_attn_block_args *,const lie_cuda_span *,lie_error *);
void lie_cuda_attn_block_multi_storage_build(const lie_cuda_attn_block_args *,const lie_cuda_attn_multi_storage_binding *,lie_cuda_attn_multi_args *,lie_cuda_attn_multi_storage *);
/* Validated prefill storage only. Dense status initialization is LIE control
 * work and dispatches no QSA numerical kernel. */
lie_status lie_cuda_attn_prefill_dense_reset_enqueue(const lie_cuda_attn_block_args *,lie_error *);
void lie_cuda_attn_prefill_storage_spans(const lie_cuda_attn_block_args *,uint32_t,lie_cuda_span [46],uint64_t [46]);
lie_status lie_cuda_attn_block_check(const lie_cuda_attn_block_args *,lie_error *);
/* Start the first tile or collect the previous tile's fault mask before reuse.
 * finish collects the last tile without advancing its temporary position. */
lie_status lie_cuda_attn_tile_control(const lie_cuda_attn_block_args *,uint32_t offset,uint32_t previous_rows,uint32_t finish,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
