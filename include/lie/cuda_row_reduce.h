/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_ROW_REDUCE_H
#define LIE_CUDA_ROW_REDUCE_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_ROW_REDUCE_ABI 1u
#define LIE_CUDA_ROW_REDUCE_MAX_ROWS 16u
/* Actual device attributes, recorded by the caller at admission. Planning
 * does not query CUDA or assume the properties of a particular platform. */
typedef struct {
    uint32_t multiprocessors, max_threads_per_multiprocessor;
} lie_cuda_row_reduce_device;
typedef struct {
    uint32_t rows, columns, block_width, block_height, num_threads;
    uint32_t step_input, step_output, ctas_per_output, grid_x;
    uint32_t input_mult[3], output_mult[2], vectorize_input, output_vec_size;
} lie_cuda_row_reduce_config;
typedef struct {
    lie_cuda_row_reduce_config config;
    uint64_t input_bytes, max_bytes, index_bytes, lse_bytes, scratch_bytes;
    uint64_t amax_offset, abs_offset, mask_offset, exp_offset, global_offset, semaphore_offset;
    uint64_t global_bytes, semaphore_bytes;
    uint32_t max_shared_bytes, scalar_shared_bytes;
} lie_cuda_row_reduce_sizes;
typedef struct {
    uint32_t abi_version, struct_bytes, rows, columns;
    lie_cuda_row_reduce_device device;
    void *stream;
    lie_cuda_span input, scratch, maximum, first_index, logsumexp, guard;
} lie_cuda_row_reduce_args;
/* Exact pinned NVIDIA PyTorch contiguous-F32 row-reduction geometry. HOST
 * metadata only; no payload access, allocation, model forward or CUDA call.
 * Shapes whose byte offsets need TensorIterator's 64-bit splitting are refused
 * explicitly. Error returns leave the caller's output object unchanged. */
lie_status lie_cuda_row_reduce_plan(uint32_t, uint32_t,
    const lie_cuda_row_reduce_device *, lie_cuda_row_reduce_sizes *, lie_error *);
lie_status lie_cuda_row_reduce_validate(const lie_cuda_row_reduce_args *,
    lie_cuda_row_reduce_sizes *, lie_error *);
/* Queues independent original max/first-index and amax, abs/equality/masking,
 * subtraction, exp, sum, log and addition. Input is contiguous F32[rows,cols];
 * a preceding selected-row BF16->F32 gather belongs to the packet producer.
 * Nonzero immutable device guard suppresses operand/output access. No HOST
 * readback, allocation, synchronization, State publication or RNG is added.
 * All loans survive event retirement, also after partial submission failure.
 * CUDA compilation, GPU arithmetic and producer integration require separate
 * qualification; HOST contracts do not establish those properties. */
lie_status lie_cuda_row_reduce_enqueue(const lie_cuda_row_reduce_args *, lie_error *);
/* Additive original separate operators. LSE preserves the amax..add stages,
 * max_index preserves only max/first-index. Enqueue LSE THEN max_index for
 * Engine.sample_draft; existing combined _picks enqueue order is unchanged.
 * The complete existing ABI1 loans are validated for either operator. */
lie_status lie_cuda_row_reduce_enqueue_lse(const lie_cuda_row_reduce_args *, lie_error *);
lie_status lie_cuda_row_reduce_enqueue_max_index(const lie_cuda_row_reduce_args *, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
