/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_SAMPLING_H
#define LIE_CUDA_SAMPLING_H
#include "lie/cuda_qmm.h"
#include "lie/sampling.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_SAMPLING_ABI 1u
#define LIE_CUDA_SAMPLING_TOP_K 64u
#define LIE_CUDA_SAMPLING_MARGIN 8u
#define LIE_CUDA_SAMPLING_CANDIDATES (LIE_CUDA_SAMPLING_TOP_K+LIE_CUDA_SAMPLING_MARGIN)
typedef struct { int32_t token;uint32_t status; } lie_cuda_sampling_result;
typedef struct { uint64_t scratch_bytes,output_bytes;uint32_t tiles; } lie_cuda_sampling_sizes;
typedef struct {
    uint32_t abi_version,struct_bytes,vocab;
    uint64_t position;lie_sampling sampling;void *stream;
    lie_cuda_span logits,scratch,output;
} lie_cuda_sampling_args;
/* BF16 vocabulary row. Fixed workspace includes the largest supported top-k
 * plus TensorFold's eight-candidate tie margin.
 * Greedy and effective top-k <=64 use the device path; other valid sampling
 * settings use the existing full-vocabulary host sampler, without truncation.
 * Metadata-only; no CUDA calls, payload reads or allocation. */
lie_status lie_cuda_sampling_plan(uint32_t,lie_cuda_sampling_sizes *,lie_error *);
lie_status lie_cuda_sampling_supported(uint32_t,const lie_sampling *,uint32_t *,lie_error *);
lie_status lie_cuda_sampling_validate(const lie_cuda_sampling_args *,lie_cuda_sampling_sizes *,lie_error *);
/* Enqueues full-row validation, ordered top-k and keyed Gumbel/top-p sampling.
 * No allocation, synchronization, RNG state, model commit or publication.
 * status=0/token>=0 on success; status=1/token=-1 for NaN/+inf/all-masked rows.
 * CUDA failure requires stream retirement before freeing borrowed spans. */
lie_status lie_cuda_sampling_enqueue(const lie_cuda_sampling_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
