/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_GRAPHS_H
#define LIE_CUDA_QWEN_SERIAL_GRAPHS_H
#include "lie/cuda_qwen_serial.h"
#include "lie/cuda_graph_context.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    uint32_t capacity,max_rows,has_mtp,buckets,entries;
    /* Owned C17 table only. CUDA graph/exec SDK storage is opaque and excluded;
     * this is neither actual physical fit nor a complete GPU memory estimate. */
    uint64_t metadata_bytes;
} lie_cuda_qwen_serial_graph_layout;
typedef enum {
    LIE_QGRAPH_DISABLED,LIE_QGRAPH_IDLE,LIE_QGRAPH_WARMING,
    LIE_QGRAPH_WAITING,LIE_QGRAPH_CAPTURING,LIE_QGRAPH_FAILED
} lie_cuda_qwen_serial_graph_phase;
typedef struct {
    lie_cuda_qwen_serial_graph_phase phase;
    uint32_t max_rows,buckets,entries,active_rows,active_context,active_mtp;
    uint64_t metadata_bytes,captures,replays,eager_warmups;
    lie_cuda_graph_context_state runtime;
} lie_cuda_qwen_serial_graph_status;
/* Exact original min(capacity,max(8192,next_power_of_two(end))). Refusal
 * preserves output; metadata only, no SDK/model/cache data is read. */
lie_status lie_cuda_qwen_serial_graph_bucket(uint32_t capacity,uint32_t end,uint32_t *,lie_error *);
lie_status lie_cuda_qwen_serial_graph_plan(uint32_t capacity,uint32_t max_rows,uint32_t has_mtp,lie_cuda_qwen_serial_graph_layout *,lie_error *);
/* Attach once to an idle primary before a session. Original twins have no
 * graphs. Reserves the complete finite HOST key table against the existing
 * family envelope before allocation. Partial failure poisons/retains the owner.
 * Creates the admitted private-pool context, but no capture, numerical work,
 * queue/event/worker or startup warm occurs. The capture queue is lazy.
 * The final model wrapper must enable this for original graphs=True. */
lie_status lie_cuda_qwen_serial_graphs_enable(lie_cuda_qwen_serial *,lie_error *);
lie_status lie_cuda_qwen_serial_graphs_snapshot(lie_cuda_qwen_serial *,lie_cuda_qwen_serial_graph_status *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
