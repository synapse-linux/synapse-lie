/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_LOGPROB_ROWS_H
#define LIE_CUDA_LOGPROB_ROWS_H
#include "lie/cuda_qmm.h"
#include "lie/cuda_gather.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_LOGPROB_ROWS_ABI 1u
typedef struct {
    uint32_t abi_version,struct_bytes,source_rows,rows,columns,multiprocessors;
    void *stream;
    lie_cuda_span input,indices,output,guard;
} lie_cuda_logprob_rows_args;
typedef struct {
    uint32_t source_rows,rows,columns,multiprocessors,dimensions,block_threads,grid_x;
    uint64_t input_bytes,index_bytes,output_bytes;
} lie_cuda_logprob_rows_sizes;
/* Original Torch9186a08b2c first-dimension BF16 index_select, I64 indices,
 * contiguous2D source/result, <=16 selected rows and32-bit index math. The
 * original SmallIndex branch, TensorInfo collapse/reduce and128-thread/SM*8
 * cap are retained. This entry REFUSES >16 rows and non32-bit element math;
 * the additive gather entry below supplies the original fallback, preserving
 * the original chunk size and choice of numerical algorithm.
 * Device SM count is admitted startup metadata, not queried in enqueue. */
lie_status lie_cuda_logprob_rows_plan(const lie_cuda_logprob_rows_args *,lie_cuda_logprob_rows_sizes *,lie_error *);
lie_status lie_cuda_logprob_rows_validate(const lie_cuda_logprob_rows_args *,lie_cuda_logprob_rows_sizes *,lie_error *);
/* One original kernel plus immutable uniform U32 guard. All used loans are
 * disjoint and retained through checked retirement. No allocation/query/
 * wait/event/worker, HOST index scan, payload read or state publication. */
lie_status lie_cuda_logprob_rows_enqueue(const lie_cuda_logprob_rows_args *,lie_error *);
/* Additive original gather_out fallback for first-dimension index_select:
 * >16 indices or source/result outside SmallIndex32-bit element math.
 * Existing SmallIndex ABI/layout/dispatch stays unchanged. Iterator index
 * expansion/restriding/coalescing and original first-dimension vectorized16
 * eligibility are retained. Generic ineligible cases retain128x8 opaque BF16
 * scatter/gather. Only32-bit TensorIterator byte-offset cases are admitted.
 * max_grid_y is actual CUDA startup metadata, never queried in enqueue. */
typedef struct {
    uint32_t abi_version,struct_bytes,max_grid_y;
    lie_cuda_logprob_rows_args source;
} lie_cuda_logprob_rows_gather_args;
typedef enum {LIE_LROWS_GATHER_GENERIC,LIE_LROWS_GATHER_VECTORIZED} lie_cuda_logprob_rows_gather_kind;
typedef struct {
    lie_cuda_logprob_rows_gather_kind kind;
    uint32_t block_threads,grid_x,grid_y;
    uint64_t input_bytes,index_bytes,output_bytes;
    lie_cuda_gather_sizes iterator;
} lie_cuda_logprob_rows_gather_sizes;
lie_status lie_cuda_logprob_rows_gather_plan(const lie_cuda_logprob_rows_gather_args *,lie_cuda_logprob_rows_gather_sizes *,lie_error *);
lie_status lie_cuda_logprob_rows_gather_validate(const lie_cuda_logprob_rows_gather_args *,lie_cuda_logprob_rows_gather_sizes *,lie_error *);
lie_status lie_cuda_logprob_rows_gather_enqueue(const lie_cuda_logprob_rows_gather_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
