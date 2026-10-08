/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_WEIGHT_WINDOW_H
#define LIE_CUDA_WEIGHT_WINDOW_H
#include "lie/cuda_memory.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_cuda_weight_window lie_cuda_weight_window;
typedef struct {
    uint32_t queued_layers,retained_events,layer_open,failed;
    uint64_t submitted_layers,oldest_waits,metadata_bytes;
} lie_cuda_weight_window_state;
/* Shared creator-owned original cold-loader window: at most two layer events.
 * before_layer waits/destroys only the oldest when two layers are queued, then
 * admits the next layer. after_layer creates/records its new event AFTER all
 * layer/attached-PLE submissions. Original current/next reads are queued by
 * the model coordinator between these calls. No serving/inference thread.
 * Pins the borrowed compute memory queue through checked close. Partial
 * creation/submission failures retain the owner and exact event handles. */
size_t lie_cuda_weight_window_storage(void);
lie_status lie_cuda_weight_window_create(lie_cuda_memory *,uint64_t metadata_budget,
    lie_cuda_weight_window **,lie_error *);
lie_status lie_cuda_weight_window_before_layer(lie_cuda_weight_window *,lie_error *);
lie_status lie_cuda_weight_window_after_layer(lie_cuda_weight_window *,lie_error *);
lie_status lie_cuda_weight_window_snapshot(lie_cuda_weight_window *,lie_cuda_weight_window_state *,lie_error *);
/* Own borrowed queue is concretely drained before any uncertain event handle
 * is destroyed. Failed retirement keeps remaining events/parent pin for retry.
 * Caller closes ReadAhead/Reader according to their started-work ownership;
 * a zero counter is never a GPU/worker completion claim. */
lie_status lie_cuda_weight_window_close(lie_cuda_weight_window **,lie_error *);
/* Successful original event-list destruction: every admitted layer has been
 * recorded. Destroy recorded events asynchronously on their owner, without an
 * extra whole-compute HOST fence. Work/storage remain on the pinned memory
 * parent's queue; caller keeps all resident loans alive. Uncertain/open/failed
 * windows refuse and require strict close. Failure retains remaining handles. */
lie_status lie_cuda_weight_window_finish(lie_cuda_weight_window **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
