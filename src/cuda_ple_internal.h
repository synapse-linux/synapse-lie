/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_PLE_INTERNAL_H
#define LIE_CUDA_PLE_INTERNAL_H
#include "lie/cuda_ple.h"
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_cuda_ple_embed(const lie_cuda_ple_args *,lie_error *);
lie_status lie_cuda_ple_gate(const lie_cuda_ple_args *,lie_error *);
lie_status lie_cuda_ple_conv(const lie_cuda_ple_args *,lie_error *);
lie_status lie_cuda_ple_prefix(const lie_cuda_ple_args *,uint32_t,lie_cuda_span,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
