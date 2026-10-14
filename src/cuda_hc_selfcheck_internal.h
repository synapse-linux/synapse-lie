/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_HC_SELFCHECK_INTERNAL_H
#define LIE_CUDA_HC_SELFCHECK_INTERNAL_H
#include "lie/cuda_hc_prompt.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed private qualification buffers only; compare bytes, never floats. */
lie_status lie_cuda_hc_compare_bytes(const lie_cuda_span expected[3],const lie_cuda_span actual[3],
    const uint64_t bytes[3],lie_cuda_span mismatch,void *stream,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
