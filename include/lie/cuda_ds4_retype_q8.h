/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_DS4_RETYPE_Q8_H
#define LIE_CUDA_DS4_RETYPE_Q8_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_DS4_RETYPE_Q8_ABI 1u
typedef struct {
    uint32_t abi_version,struct_bytes,rows,columns;
    void *stream;
    lie_cuda_span f16,q8,fault;
} lie_cuda_ds4_retype_q8_args;
typedef struct { uint64_t source_bytes,output_bytes,blocks; } lie_cuda_ds4_retype_q8_sizes;
/* DS4 quantize_q8_0: lossy F16 -> Q8_0, 32 consecutive weights/block.
 * Compute scale and reciprocal in F32; round codes away from zero at ties;
 * round only the stored scale to F16. Preserve the original source allocation.
 * GPU spans are non-overlapping and retained through stream completion.
 * Caller initializes fault=0 and checks it after completion before publishing
 * output. Non-finite input sets sticky fault=1; resulting output is unusable.
 * Enqueue allocates nothing and never waits. This primitive does not select
 * tensors, admit memory, publish a model view or change inference policy. */
lie_status lie_cuda_ds4_retype_q8_plan(const lie_cuda_ds4_retype_q8_args *,
    lie_cuda_ds4_retype_q8_sizes *,lie_error *);
lie_status lie_cuda_ds4_retype_q8_validate(const lie_cuda_ds4_retype_q8_args *,
    lie_cuda_ds4_retype_q8_sizes *,lie_error *);
lie_status lie_cuda_ds4_retype_q8_enqueue(const lie_cuda_ds4_retype_q8_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
