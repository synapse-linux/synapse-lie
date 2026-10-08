/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_REDUCE_H
#define LIE_CUDA_REDUCE_H
#include "lie/cuda_row_reduce.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_REDUCE_ABI 1u
#define LIE_CUDA_REDUCE_MAX_ROWS 65535u
enum {LIE_CUDA_REDUCE_ARGMAX_BF16=0,LIE_CUDA_REDUCE_MAX_F64=1,LIE_CUDA_REDUCE_SUM_I64=2,LIE_CUDA_REDUCE_MEAN_F32=3};
typedef struct {
    lie_cuda_row_reduce_config config;
    uint32_t op,scalar_bytes,accumulator_bytes,shared_bytes;
    uint32_t input_dims,output_dims;
    uint64_t input_stride_bytes,output_stride_bytes,input_row_stride_bytes;
    uint64_t input_bytes,values_bytes,indices_bytes,scratch_bytes;
    uint64_t global_bytes,semaphore_bytes,semaphore_offset;
} lie_cuda_reduce_sizes;
typedef struct {
    uint32_t abi_version,struct_bytes,op,rows,columns;
    lie_cuda_row_reduce_device device;
    void *stream;
    lie_cuda_span input,values,indices,scratch,guard;
} lie_cuda_reduce_args;
/* Shared HOST metadata contract for original contiguous NVIDIA reductions.
 * BF16 argmax reads BF16 directly, accumulates Float/I64 and outputs I64 only;
 * F64 max keeps both F64 values and I64 indices as original max(...).values;
 * I64 sum accumulates/outputs I64; F32 mean retains original MeanOps F32
 * accumulation/project factor and outputs F32. Whole cohorts are preserved.
 * Input-vector/scalar paths accept scalar-aligned base slices and retain the
 * original head/tail alignment inside ReduceOp. Output-vector paths require
 * the admitted vector alignment. Singleton reductions retain their geometry.
 * BF16 argmax columns1 uses original fill_, a separate unported branch: refuse
 * explicitly. Other singleton reductions use original coalesced geometry.
 * The original 32-bit byte-index bound is retained; errors preserve output. */
lie_status lie_cuda_reduce_plan(uint32_t,uint32_t,uint32_t,
    const lie_cuda_row_reduce_device *,lie_cuda_reduce_sizes *,lie_error *);
lie_status lie_cuda_reduce_validate(const lie_cuda_reduce_args *,lie_cuda_reduce_sizes *,lie_error *);
/* Queues one original reduction after its semaphore reset if global. No
 * payload read, allocation/query, readback, worker/event/wait, RNG or accepted
 * State publication. Caller retains every used loan through completion/drain
 * even after partial failures. Unused output/scratch loans must be empty.
 * No CUDA/vendor math qualification follows from HOST or source checks. */
lie_status lie_cuda_reduce_enqueue(const lie_cuda_reduce_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
