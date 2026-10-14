/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_GRAPH_H
#define LIE_CUDA_MODELOPT_GRAPH_H
#include "lie/cuda_modelopt_bind.h"
#include "lie/cuda_graph_context.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_cuda_modelopt_graph lie_cuda_modelopt_graph;
typedef struct {
    uint32_t max_rows,capacity,layers;
    uint64_t metadata_budget_bytes;
} lie_cuda_modelopt_graph_options;
typedef struct {
    uint32_t entries;
    uint64_t captures,eager_warmups,replays,metadata_bytes;
} lie_cuda_modelopt_graph_state;
/* Pinned Graphs._bucket: min(capacity,max(8192,next_power_of_two(end))). */
lie_status lie_cuda_modelopt_graph_bucket(uint32_t capacity,uint32_t end,
    uint32_t *bucket,lie_error *);
/* The graph owner retains static decode-key captures and their private CUDA
 * graph pool. It never captures staging, sampling or State commit. */
lie_status lie_cuda_modelopt_graph_create(lie_cuda_memory *,
    const lie_cuda_modelopt_graph_options *,lie_cuda_modelopt_graph **,lie_error *);
/* Reuse the previously bound numerical operands for a captured row/parity
 * at the current context bucket. A new bucket binds once; all descriptor
 * storage is admitted at create and remains owned until graph close. */
lie_status lie_cuda_modelopt_graph_bind(lie_cuda_modelopt_graph *,
    const lie_qwen_modelopt_text_weights *,
    const lie_cuda_modelopt_text_weights *,
    const lie_cuda_modelopt_serial_bind *,
    lie_cuda_modelopt_layer_args *,uint32_t,
    lie_cuda_modelopt_compute_args *,lie_error *);
/* Original first-key order: eager compute, completed device barrier,
 * thread-local capture on the shared private pool, completed barrier, replay.
 * Later matching keys only replay. A first key may block the creator during
 * the original capture barriers; warm keys before serving to avoid that.
 * Caller retains all weights, State, scratch and Buffer spans through close. */
lie_status lie_cuda_modelopt_graph_forward(lie_cuda_modelopt_graph *,
    const lie_qwen_modelopt_text_weights *,
    const lie_cuda_modelopt_text_weights *,
    const lie_cuda_modelopt_serial_bind *,
    const lie_cuda_modelopt_compute_args *,lie_error *);
lie_status lie_cuda_modelopt_graph_snapshot(lie_cuda_modelopt_graph *,
    lie_cuda_modelopt_graph_state *,lie_error *);
lie_status lie_cuda_modelopt_graph_close(lie_cuda_modelopt_graph **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
