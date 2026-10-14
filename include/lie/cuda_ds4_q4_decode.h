/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_DS4_Q4_DECODE_H
#define LIE_CUDA_DS4_Q4_DECODE_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_DS4_Q4_DECODE_ABI 1u
typedef struct {
    uint32_t abi_version,struct_bytes,m,n,k,input_stride,output_f32;
    void *stream;
    lie_cuda_span x,weights,output,guard;
} lie_cuda_ds4_q4_decode_args;
typedef struct {uint64_t input_bytes,weight_bytes,output_bytes;} lie_cuda_ds4_q4_decode_sizes;
/* Original GGUF Q4_0, BF16 input, 1..8 decode rows. Caller owns phase,
 * memory and stream. Optional immutable U32 guard suppresses all stores.
 * No allocation, conversion, CPU forward or synchronization in enqueue.
 * All input/output/guard spans are disjoint and live through completion. */
lie_status lie_cuda_ds4_q4_decode_plan(const lie_cuda_ds4_q4_decode_args *,lie_cuda_ds4_q4_decode_sizes *,lie_error *);
lie_status lie_cuda_ds4_q4_decode_validate(const lie_cuda_ds4_q4_decode_args *,lie_cuda_ds4_q4_decode_sizes *,lie_error *);
lie_status lie_cuda_ds4_q4_decode_enqueue(const lie_cuda_ds4_q4_decode_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
