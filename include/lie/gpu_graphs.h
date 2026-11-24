/* SPDX-License-Identifier: MIT */
#ifndef LIE_GPU_GRAPHS_H
#define LIE_GPU_GRAPHS_H
#include "lie/status.h"
#include "lie/host_allocator.h"
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_GPU_GRAPHS_ABI 1u
typedef struct lie_gpu_graphs lie_gpu_graphs;
typedef lie_status (*lie_gpu_graph_body)(void *, lie_error *);
typedef bool (*lie_gpu_graph_key_filter)(void *, uint64_t);
typedef struct {
    void *context;
    /* A failed begin leaves no capture. End reports whether capture has
     * ended even on failure. graph is an in/out retained handle: publish only
     * into NULL and never replace/drop a previous partial handle. */
    lie_status (*begin)(void *, lie_error *);
    lie_status (*end)(void *, void **graph, bool *ended, lie_error *);
    lie_status (*instantiate)(void *, void *graph, void **executable, lie_error *);
    /* Failed destruction retains the exact handle. */
    lie_status (*destroy_graph)(void *, void *graph, lie_error *);
    lie_status (*destroy_executable)(void *, void *executable, lie_error *);
    lie_status (*launch)(void *, void *executable, lie_error *);
    lie_status (*drain)(void *, lie_error *);
} lie_gpu_graph_operations;
typedef struct {
    uint32_t abi_version, struct_bytes;
    size_t metadata_budget; /* Zero preserves unbounded shape metadata. */
    lie_host_allocator allocator;
} lie_gpu_graph_options;
typedef struct {
    uint32_t device;
    void *stream; /* Borrowed; may be a backend default stream. */
    size_t keys, warmed, executables, captured_graphs, metadata_bytes;
    bool capture_open, failed, closing;
} lie_gpu_graph_info;
typedef enum {
    LIE_GPU_GRAPH_BODY_UNKNOWN = 0,
    LIE_GPU_GRAPH_BODY_EAGER,
    LIE_GPU_GRAPH_BODY_CAPTURE
} lie_gpu_graph_body_route;
/* Creator-thread observation inside the current synchronous body only. This
 * does not query the backend, enter an owner, allocate or change its state.
 * An unrelated stream, another thread, replay and calls
 * outside a managed body return UNKNOWN. Nested bodies restore the outer
 * observation on return, including failure. NULL is a valid default stream.
 * UNKNOWN is not evidence for eager execution or an optimization envelope. */
lie_gpu_graph_body_route lie_gpu_graphs_current_body_route(void *stream);
/* Creator-thread ownership; no global registry, GPU call or eager capture.
 * Backend/body/filter/allocator callbacks are synchronous and cannot throw
 * or reenter. Metadata reservation precedes body or capture side effects. */
lie_status lie_gpu_graphs_open(uint32_t, void *, const lie_gpu_graph_operations *,
    const lie_gpu_graph_options *, lie_gpu_graphs **, lie_error *);
/* First shape runs eagerly. Graph-disabled calls also mark a successful shape
 * warm. Thereafter capture: begin/body/end/instantiate/destroy/launch, followed
 * by the optional original stream drain. Replay never calls the body.
 * Any backend/body fault forbids new runs; retained resources remain closable. */
lie_status lie_gpu_graphs_run(lie_gpu_graphs *, uint64_t key, bool graph,
    lie_gpu_graph_body, void *, bool synchronize, lie_error *);
lie_status lie_gpu_graphs_contains(lie_gpu_graphs *, uint64_t key, bool *, lie_error *);
lie_status lie_gpu_graphs_inspect(lie_gpu_graphs *, lie_gpu_graph_info *, lie_error *);
/* NULL filter selects every key. clear_warm=false retains original shape
 * warmup after selective graph retirement. drain=true explicitly retires the
 * queue before destruction; false requires a caller-proven retired queue.
 * Failed destruction retains handles and poisons future runs, never clears
 * a failed record. Retry invalidation/close is allowed. */
lie_status lie_gpu_graphs_invalidate(lie_gpu_graphs *, lie_gpu_graph_key_filter,
    void *, bool clear_warm, bool drain, lie_error *);
/* Finish a retained capture, drain queued consumers, then destroy executables
 * and captured graphs. Failed close retains the exact root for retry. No
 * borrowed model/state/stream may be released before successful close. */
lie_status lie_gpu_graphs_close(lie_gpu_graphs **, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
