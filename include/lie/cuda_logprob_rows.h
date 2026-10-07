/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_LOGPROB_ROWS_H
#define LIE_CUDA_LOGPROB_ROWS_H
#include "lie/cuda_qmm.h"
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
 * cap are retained. This covers the Qwen original128MiB capture width.
 * >16 selected rows require original gather fast-path support and REFUSE
 * here; never silently substitute another algorithm or split them differently.
 * Device SM count is admitted startup metadata, not queried in enqueue. */
lie_status lie_cuda_logprob_rows_plan(const lie_cuda_logprob_rows_args *,lie_cuda_logprob_rows_sizes *,lie_error *);
lie_status lie_cuda_logprob_rows_validate(const lie_cuda_logprob_rows_args *,lie_cuda_logprob_rows_sizes *,lie_error *);
/* One original kernel plus immutable uniform U32 guard. All used loans are
 * disjoint and retained through checked retirement. No allocation/query/
 * wait/event/worker, HOST index scan, payload read or state publication. */
lie_status lie_cuda_logprob_rows_enqueue(const lie_cuda_logprob_rows_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
