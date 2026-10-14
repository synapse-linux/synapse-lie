/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_HC_H
#define LIE_CUDA_MODELOPT_HC_H
#include "lie/cuda_qwen_bf16_mm.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Pinned forward.py::_readout_b16: glue.hc_normed, BF16 down with F32
 * output, glue.hc_act, BF16 up, glue.hc_mix. The pending writeback is the
 * separate existing HC operation. All loans stay on the creator's stream. */
typedef struct {
    uint32_t abi_version,struct_bytes,rows,dims,streams,low,has_inject;
    float epsilon;
    void *stream;
    lie_cuda_span h,pss,scale,normed,norm_sums;
    lie_cuda_span down,act,act_sums,inject,up,mixed,mix_sums;
    lie_cuda_span down_weight,up_weight,down_partials,up_partials;
} lie_cuda_modelopt_hc_args;
typedef struct {
    lie_cuda_qwen_bf16_mm_sizes down,up;
} lie_cuda_modelopt_hc_sizes;
lie_status lie_cuda_modelopt_hc_plan(const lie_cuda_modelopt_hc_args *,lie_cuda_modelopt_hc_sizes *,lie_error *);
lie_status lie_cuda_modelopt_hc_validate(const lie_cuda_modelopt_hc_args *,lie_cuda_modelopt_hc_sizes *,lie_error *);
lie_status lie_cuda_modelopt_hc_enqueue(const lie_cuda_modelopt_hc_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
