/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_RUNTIME_H
#define LIE_CUDA_MODELOPT_RUNTIME_H
#include "lie/cuda_modelopt_model.h"
#include "lie/io.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_MODELOPT_RUNTIME_ABI 1u
typedef struct lie_cuda_modelopt_runtime lie_cuda_modelopt_runtime;
typedef struct {
    uint32_t abi_version,struct_bytes,memory_events;
    lie_wake_options io_wake;
    lie_io_options io;
    lie_cuda_memory_options memory;
    lie_cuda_modelopt_model_options model;
} lie_cuda_modelopt_runtime_options;
/* C17 text runtime shared by a benchmark, server or future client. It owns
 * one notified I/O queue, one queued CUDA allocator, the ModelOpt model and
 * their wake/completion lifetimes. The validated catalogue/index are borrowed
 * through checked close; capacity admission and tokenizer policy stay with
 * the caller. A partial create retains a closable nonnull owner. */
lie_status lie_cuda_modelopt_runtime_create(const lie_qwen_modelopt_text_weights *,
    const lie_cuda_modelopt_runtime_options *,lie_cuda_modelopt_runtime **,
    lie_error *);
lie_status lie_cuda_modelopt_runtime_advance(lie_cuda_modelopt_runtime *,
    uint32_t *ready,lie_error *);
lie_status lie_cuda_modelopt_runtime_serial(lie_cuda_modelopt_runtime *,
    lie_cuda_modelopt_serial **,lie_error *);
lie_status lie_cuda_modelopt_runtime_serial_release(lie_cuda_modelopt_runtime *,
    lie_error *);
/* Wait only for model-owned I/O/GPU notification, never for GPU computation
 * on a CPU worker. A timeout is a successful wake=0; the caller owns its
 * overall deadline. The I/O wake is drained before the next advance; the
 * CUDA bridge drains its own notice when observed by model/consumers. */
lie_status lie_cuda_modelopt_runtime_wait(lie_cuda_modelopt_runtime *,
    uint32_t timeout_ms,uint32_t *woken,lie_error *);
/* Model and its borrowed consumers must be idle/retired. Close preserves
 * every failed or in-flight owner for a checked retry. */
lie_status lie_cuda_modelopt_runtime_close(lie_cuda_modelopt_runtime **,
    lie_error *);
#ifdef __cplusplus
}
#endif
#endif
