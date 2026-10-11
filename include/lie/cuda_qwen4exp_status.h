/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_STATUS_H
#define LIE_CUDA_QWEN4EXP_STATUS_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_CUDA_QWEN4EXP_STATUS_ABI 1u
#define LIE_CUDA_QWEN4EXP_STATUS_SOURCE_LIMIT 128u
typedef struct {
    uint32_t abi_version,struct_bytes,source_count;
    void *stream;
    const lie_cuda_span *sources;
    lie_cuda_span result;
} lie_cuda_qwen4exp_status_args;
typedef struct { uint32_t source_count;uint64_t result_bytes; } lie_cuda_qwen4exp_status_sizes;

/* ORs the device-side sticky status words in stream order into one caller-owned
 * U32 result. The result is suitable for lie_cuda_qwen_state_seal. Duplicate
 * sources are allowed because layer wrappers intentionally share a sticky
 * word; result must be disjoint from every source. */
lie_status lie_cuda_qwen4exp_status_plan(const lie_cuda_qwen4exp_status_args *,
    lie_cuda_qwen4exp_status_sizes *,lie_error *);
lie_status lie_cuda_qwen4exp_status_validate(const lie_cuda_qwen4exp_status_args *,
    lie_cuda_qwen4exp_status_sizes *,lie_error *);
lie_status lie_cuda_qwen4exp_status_enqueue(const lie_cuda_qwen4exp_status_args *,
    lie_error *);

#ifdef __cplusplus
}
#endif
#endif
