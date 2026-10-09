/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_PLE_H
#define LIE_CUDA_MODELOPT_PLE_H
#include "lie/cuda_ple.h"
#include "lie/cuda_qwen_bf16_mm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_MODELOPT_PLE_ABI 1u
/* TensorFold ModelOpt ple_block: selected host table rows are already staged
 * into ple.buffers, then embed, two BF16 projections, gate and conv run on one
 * stream. The legacy ple.key/value QMM fields are unused. A 16-bit table is
 * the published BF16/FP8/NVFP4 host-dequantized path; affine4 remains 4-bit.
 * BF16 split-K partials are explicit caller-owned loans. */
typedef struct {
    uint32_t abi_version,struct_bytes,inplace;
    lie_cuda_ple_args ple;
    lie_cuda_qwen_bf16_mm_args key,value;
} lie_cuda_modelopt_ple_args;
typedef struct {
    lie_cuda_ple_sizes ple;
    lie_cuda_qwen_bf16_mm_sizes key,value;
} lie_cuda_modelopt_ple_sizes;
lie_status lie_cuda_modelopt_ple_validate(const lie_cuda_modelopt_ple_args *,
    lie_cuda_modelopt_ple_sizes *,lie_error *);
/* Submission is asynchronous. Retain all table, weight, buffer and partial
 * loans until the shared stream's completion/status boundary. */
lie_status lie_cuda_modelopt_ple_enqueue(const lie_cuda_modelopt_ple_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
