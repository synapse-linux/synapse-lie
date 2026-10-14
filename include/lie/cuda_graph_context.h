/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_GRAPH_CONTEXT_H
#define LIE_CUDA_GRAPH_CONTEXT_H
#include "lie/cuda_memory.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_cuda_graph_context lie_cuda_graph_context;
/* Creator-owned stable metadata. Opaque handles are CUDA resources; no SDK or
 * upstream type enters the C17 ABI. Initialize empty and retain through close. */
typedef struct {
    lie_cuda_graph_context *owner;
    void *graph,*executable;
    uint32_t pool_reference,capture_open,ended,finished;
    uint64_t nodes;
} lie_cuda_graph_capture;
typedef struct {
    uint32_t capture_open,failed,references;
    uint64_t barriers,captures,replays,metadata_bytes;
    lie_cache_pool_private_state allocator;
} lie_cuda_graph_context_state;
size_t lie_cuda_graph_context_storage(void);
/* One Graphs pool handle; capture stream is shared/lazy within the pinned
 * model/device memory owner. Partial create retains the context on failure. */
lie_status lie_cuda_graph_context_create(lie_cuda_memory *,uint64_t metadata_budget,lie_cuda_graph_context **,lie_error *);
/* Original outer synchronize, then context synchronize/empty-cache, private
 * routing before thread-local BeginCapture. Caller switches only numerical
 * enqueue bindings to the returned capture stream, then restores them after
 * end, also on failure. Capture stays inside one creator dispatch call. */
lie_status lie_cuda_graph_capture_begin(lie_cuda_graph_context *,lie_cuda_graph_capture *,void **stream,lie_error *);
/* Ordered capture on the memory owner's compute stream. It stays behind prior
 * work in that stream and returns without a device-wide barrier. The captured
 * body must use only preallocated operands and must not call the memory/cache
 * allocator; use this mode for static model decode graphs with fixed scratch. */
lie_status lie_cuda_graph_capture_begin_ordered(lie_cuda_graph_context *,
    lie_cuda_graph_capture *,void **stream,lie_error *);
/* End on the active capture stream and instantiate with the original
 * AutoFreeOnLaunch/UseNodePriority flags. Retain all partial handles. Finish
 * performs the original outer post-capture device synchronize for allocator-
 * routed captures; ordered captures remain on the owner's queue without a
 * device-wide wait. Replay always targets the owner's compute queue. */
lie_status lie_cuda_graph_capture_end(lie_cuda_graph_context *,lie_cuda_graph_capture *,lie_error *);
lie_status lie_cuda_graph_capture_finish(lie_cuda_graph_context *,lie_cuda_graph_capture *,lie_error *);
lie_status lie_cuda_graph_capture_launch(lie_cuda_graph_context *,lie_cuda_graph_capture *,void *stream,lie_error *);
lie_status lie_cuda_graph_context_abort(lie_cuda_graph_context *,lie_error *);
/* All replays must concretely drain before close. Destroy exec then graph,
 * then release its private-pool reference; failed operations keep exact owners. */
lie_status lie_cuda_graph_capture_close(lie_cuda_graph_context *,lie_cuda_graph_capture *,lie_error *);
lie_status lie_cuda_graph_context_snapshot(lie_cuda_graph_context *,lie_cuda_graph_context_state *,lie_error *);
/* Original Graphs.warm final device barrier, outside every capture. */
lie_status lie_cuda_graph_context_synchronize(lie_cuda_graph_context *,lie_error *);
lie_status lie_cuda_graph_context_close(lie_cuda_graph_context **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
