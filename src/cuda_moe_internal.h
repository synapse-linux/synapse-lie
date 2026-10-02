/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MOE_INTERNAL_H
#define LIE_CUDA_MOE_INTERNAL_H
#include "lie/cuda_moe.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Private numerical entry points; caller validates the complete composition. */
lie_status lie_cuda_moe_router(const lie_cuda_moe_args *,lie_error *);
lie_status lie_cuda_moe_select(const lie_cuda_moe_args *,lie_error *);
lie_status lie_cuda_moe_combine(const lie_cuda_moe_args *,lie_error *);
lie_status lie_cuda_moe_router_guard(const lie_cuda_moe_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_moe_select_guard(const lie_cuda_moe_args *,lie_cuda_span,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
