/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_FINISH_H
#define LIE_CUDA_MODELOPT_FINISH_H
#include "lie/cuda_modelopt_layer.h"
#include "lie/cuda_row_gather.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_MODELOPT_FINISH_ABI 1u
/* TensorFold forward.finish, TP1. `end_count` is zero for the default last
 * prompt row, one for `last`, or greater than one for DEVICE I64 `ends`.
 * With multiple ends, selected_streams/selected_pss are disjoint scratch and
 * gather_status is checked after stream completion. The caller retains all
 * spans, including pending MoE and the original activation, until completion.
 * `logits=0` still performs mixer readout, as the original does. */
typedef struct {
    uint32_t abi_version,struct_bytes,rows,prefill,logits,end_count,last;
    const lie_cuda_qwen_modelopt_tail_weights *weights;
    const lie_cuda_modelopt_pending *pending;
    lie_cuda_span h,streams,pss,ends,selected_streams,selected_pss,gather_status;
    lie_cuda_modelopt_hc_args mixer;
    lie_cuda_modelopt_face_args head;
} lie_cuda_modelopt_finish_args;
lie_status lie_cuda_modelopt_finish_validate(const lie_cuda_modelopt_finish_args *,lie_error *);
lie_status lie_cuda_modelopt_finish_enqueue(const lie_cuda_modelopt_finish_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
