/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_RESOURCES_H
#define LIE_CUDA_QWEN4EXP_RESOURCES_H
#include "lie/cuda_direct_reader.h"
#include "lie/cuda_qwen4exp_weights.h"
#include "lie/qwen4exp_ple_table.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_QWEN4EXP_RESOURCES_ABI 1u
typedef struct lie_cuda_qwen4exp_resources lie_cuda_qwen4exp_resources;
typedef struct {
    uint32_t abi_version,struct_bytes,memory_events;
    uint64_t reader_budget_bytes;
    lie_cuda_memory_options memory;
    lie_cuda_qwen4exp_weights_options weights;
    lie_qwen4exp_ple_table_options ple;
    lie_io_options io;
} lie_cuda_qwen4exp_resources_options;
typedef struct {
    lie_cuda_memory *memory;
    lie_cuda_qwen4exp_weights *weights;
    lie_qwen4exp_ple_table *table;
    lie_io *io;
} lie_cuda_qwen4exp_resources_view;
/* Creator-thread startup shared by bench and serving clients. The caller
 * admits the complete model/session memory plan before this call. Original
 * GGUF/model are borrowed through successful retirement. Weights are loaded
 * once; request runtimes borrow this persistent group. No HTTP or sampling
 * policy, model forward, new numerical worker, or alternate weight path.
 * Failure may return a partial group: retain it and call retire_step. */
lie_status lie_cuda_qwen4exp_resources_create(const lie_qwen4exp_gguf *,
    const lie_cuda_qwen4exp_resources_options *,lie_cuda_qwen4exp_resources **,
    lie_error *);
/* Use the complete runtime admission's GDN selection, independent of the
 * resident budget also used for packed expert storage. */
lie_status lie_cuda_qwen4exp_resources_create_gdn(const lie_qwen4exp_gguf *,
    const lie_cuda_qwen4exp_resources_options *,uint32_t gdn_admitted,
    lie_cuda_qwen4exp_resources **,lie_error *);
lie_status lie_cuda_qwen4exp_resources_borrow(lie_cuda_qwen4exp_resources *,
    lie_cuda_qwen4exp_resources_view *,lie_error *);
/* All request runtimes/loans MUST be retired before starting group retirement.
 * Stops the existing I/O pool and returns without waiting on worker exit.
 * LIE_OK with a nonnull group means pending; wait on fd(), then retry.
 * Success sets *group=NULL only after every child has closed. Any close
 * failure preserves the group and still-live parents for a checked retry. */
lie_status lie_cuda_qwen4exp_resources_retire_step(lie_cuda_qwen4exp_resources **,
    lie_error *);
int lie_cuda_qwen4exp_resources_fd(const lie_cuda_qwen4exp_resources *);
#ifdef __cplusplus
}
#endif
#endif
