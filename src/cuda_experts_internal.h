/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_EXPERTS_INTERNAL_H
#define LIE_CUDA_EXPERTS_INTERNAL_H
#include "lie/cuda_experts.h"
#include <cuda_runtime_api.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Private numerical-port ABI. SDK types remain inside this binding. */
lie_status lie_expert_decode_prepare(lie_kernel_setup *,lie_cuda_expert_launch *,lie_error *);
lie_status lie_expert_prefill_prepare(lie_kernel_setup *,lie_error *);
cudaError_t lie_expert_route(const lie_cuda_expert_plan *,const lie_cuda_expert_plan_sizes *);
cudaError_t lie_expert_decode(const lie_cuda_expert_args *,const lie_cuda_expert_plan_sizes *);
cudaError_t lie_expert_prefill(const lie_cuda_expert_args *,const lie_cuda_expert_plan_sizes *);
#ifdef __cplusplus
}
#endif
#endif
