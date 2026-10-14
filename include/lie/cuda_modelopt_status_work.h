/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_STATUS_WORK_H
#define LIE_CUDA_MODELOPT_STATUS_WORK_H
#include "lie/cuda_modelopt_bind.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Carve the scratch owner's durable status allocation into disjoint PLE and
 * attention-ordinal work. Arrays are caller-owned metadata; device storage
 * remains borrowed from scratch through completed fault collection. The
 * planned row window may exceed the active segment's rows. No GPU work. */
lie_status lie_cuda_modelopt_status_work_borrow(
    const lie_qwen_modelopt_text_weights *,const lie_cuda_modelopt_scratch_view *,
    lie_cuda_modelopt_attn_work *attention,uint32_t attention_capacity,
    lie_cuda_span *ple_status,uint32_t ple_status_capacity,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
