/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_GRAPH_STORAGE_H
#define LIE_CUDA_QWEN4EXP_GRAPH_STORAGE_H
#include "lie/cuda_qwen4exp_graph_init.h"
#include "lie/cuda_memory.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_CUDA_QWEN4EXP_GRAPH_STORAGE_ABI 1u
typedef struct lie_cuda_qwen4exp_graph_storage lie_cuda_qwen4exp_graph_storage;
typedef enum {
    LIE_QWEN4EXP_GRAPH_H,
    LIE_QWEN4EXP_GRAPH_PSS,
    LIE_QWEN4EXP_GRAPH_LOGITS,
    LIE_QWEN4EXP_GRAPH_INV_FREQ,
    LIE_QWEN4EXP_GRAPH_TILE_CONTROL,
    LIE_QWEN4EXP_GRAPH_STATUS,
    LIE_QWEN4EXP_GRAPH_DEVICE_SPAN_COUNT
} lie_cuda_qwen4exp_graph_device_span;
typedef struct {
    uint32_t abi_version,struct_bytes;
    uint64_t device_bytes,pinned_bytes;
    uint64_t device_offset[LIE_QWEN4EXP_GRAPH_DEVICE_SPAN_COUNT];
    uint64_t device_span_bytes[LIE_QWEN4EXP_GRAPH_DEVICE_SPAN_COUNT];
} lie_cuda_qwen4exp_graph_storage_layout;
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_cuda_qwen4exp_graph_init_options graph;
    uint64_t device_budget_bytes,pinned_budget_bytes;
} lie_cuda_qwen4exp_graph_storage_options;
typedef struct {
    lie_cuda_qwen4exp_graph_init_sizes graph;
    lie_cuda_qwen4exp_graph_storage_layout storage;
    uint64_t metadata_bytes;
} lie_cuda_qwen4exp_graph_storage_sizes;

/* Pure C17 row-storage plan. Each device view is 256-byte aligned inside one
 * arena; the SSD-gathered PLE rows use one separate pinned host allocation. */
lie_status lie_cuda_qwen4exp_graph_storage_layout_make(
    const lie_cuda_qwen4exp_graph_init_sizes *,uint64_t device_budget_bytes,
    uint64_t pinned_budget_bytes,lie_cuda_qwen4exp_graph_storage_layout *,
    lie_error *);
lie_status lie_cuda_qwen4exp_graph_storage_layout_bind(
    const lie_cuda_qwen4exp_graph_storage_layout *,lie_cuda_span device_arena,
    lie_cuda_span pinned_ple,lie_cuda_qwen4exp_graph_init_options *,lie_error *);

/* Allocates persistent graph rows/status through the shared device allocator
 * and pinned PLE gather output. It initializes the 32 original F64-computed,
 * F32-stored RoPE frequencies from the validated GGUF theta. It owns one
 * shared-memory queue pin until checked close. It does not own weights, dynamic
 * recurrent/KV state, decoder scratch, the SSD table, or tokenization. */
lie_status lie_cuda_qwen4exp_graph_storage_plan(
    const lie_qwen4exp_gguf *,const lie_cuda_qwen4exp_graph_storage_options *,
    lie_cuda_qwen4exp_graph_storage_sizes *,lie_error *);
lie_status lie_cuda_qwen4exp_graph_storage_create(
    lie_cuda_memory *,const lie_qwen4exp_gguf *,
    const lie_cuda_qwen4exp_graph_storage_options *,
    lie_cuda_qwen4exp_graph_storage **,lie_error *);
lie_status lie_cuda_qwen4exp_graph_storage_options_get(
    const lie_cuda_qwen4exp_graph_storage *,
    lie_cuda_qwen4exp_graph_init_options *,lie_error *);
/* Call only after every graph consumer and H2D transfer has retired. A failed
 * retire/free/unpin preserves the owner and its remaining concrete resources. */
lie_status lie_cuda_qwen4exp_graph_storage_close(
    lie_cuda_qwen4exp_graph_storage **,lie_error *);

#ifdef __cplusplus
}
#endif
#endif
