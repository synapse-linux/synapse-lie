/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_HC_INTERNAL_H
#define LIE_CUDA_HC_INTERNAL_H
#include "lie/cuda_hc.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Fragment-only execution projection. Shape descriptors may still be built
 * privately for planning; tiled HC must never submit them to fragment QMM. */
void lie_cuda_hc_projections(const lie_cuda_hc_args *,lie_cuda_qmm_args *,lie_cuda_qmm_args *);
int lie_cuda_hc_fused_eligible(const lie_cuda_hc_args *,const lie_cuda_hc_sizes *);
lie_status lie_cuda_hc_norm_down(const lie_cuda_hc_args *,uint32_t,lie_error *);
lie_status lie_cuda_hc_up_mix(const lie_cuda_hc_args *,lie_error *);
lie_status lie_cuda_hc_norm_down_guard(const lie_cuda_hc_args *,uint32_t,lie_cuda_span,lie_error *);
lie_status lie_cuda_hc_up_mix_guard(const lie_cuda_hc_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_hc_norm(const lie_cuda_hc_args *,lie_error *);
lie_status lie_cuda_hc_act(const lie_cuda_hc_args *,uint32_t parts,lie_error *);
/* F32 down result from bf16.matmul(f32=True): divide before BF16 rounding. */
lie_status lie_cuda_hc_act_f32(const lie_cuda_hc_args *,lie_error *);
lie_status lie_cuda_hc_mix(const lie_cuda_hc_args *,lie_error *);
lie_status lie_cuda_hc_norm_guard(const lie_cuda_hc_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_hc_act_guard(const lie_cuda_hc_args *,uint32_t parts,lie_cuda_span,lie_error *);
lie_status lie_cuda_hc_mix_guard(const lie_cuda_hc_args *,lie_cuda_span,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
