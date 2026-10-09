/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_FLOW_H
#define LIE_CUDA_MODELOPT_FLOW_H
#include "lie/cuda_modelopt_step.h"
#include "lie/cuda_completion.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_MODELOPT_FLOW_ABI 1u
typedef struct lie_cuda_modelopt_flow lie_cuda_modelopt_flow;
typedef enum {
    LIE_MODELOPT_FLOW_IDLE,LIE_MODELOPT_FLOW_ROWS,LIE_MODELOPT_FLOW_STAGE,
    LIE_MODELOPT_FLOW_GPU,LIE_MODELOPT_FLOW_OUTPUT,LIE_MODELOPT_FLOW_FAILED,
    LIE_MODELOPT_FLOW_AWAIT_COMMIT,LIE_MODELOPT_FLOW_COMMIT_GPU
} lie_cuda_modelopt_flow_phase;
typedef struct {
    lie_cuda_modelopt_flow_phase phase;
    uint32_t row_result_held,output_held,failed;
    uint64_t submissions,completed;
} lie_cuda_modelopt_flow_state;
/* One creator-owned serial text window at a time, independent of HTTP and
 * clients. The caller owns the already-loaded model, State, Buffers, scratch,
 * status collector, table pipeline and completion bridge. It holds every
 * descriptor and token span until output_retire/checked close. start launches
 * only a bounded HOST row future. advance polls its result and the staging
 * event, submits stage/compute and an optional known-prefix commit, arms the
 * existing CUDA completion, then validates the pinned diagnostic. FIRST and
 * MIDDLE full-keep prompt chunks expose queue-only output so the next chunk
 * can be submitted after pinned staging retires; LAST validates the sticky
 * GPU fault result and completes the entire same-stream series. Decode
 * with commit.keep=0 exposes logits before the Python-order sampling choice;
 * output_retire then requires commit(keep) or discard before another window.
 * No extra inference thread or blocking wait is introduced. On failure the
 * caller must treat HOST/DEVICE State and output as poisoned. */
lie_status lie_cuda_modelopt_flow_create(lie_qwen_ple_pipeline *,lie_cuda_completion *,
    lie_cuda_modelopt_flow **,lie_error *);
lie_status lie_cuda_modelopt_flow_start(lie_cuda_modelopt_flow *,
    const lie_cuda_modelopt_step_args *,uint64_t *ids,size_t ids_capacity,
    uint32_t *accepted,lie_error *);
lie_status lie_cuda_modelopt_flow_advance(lie_cuda_modelopt_flow *,
    uint32_t *ready,lie_error *);
/* SINGLE/LAST expose completed zero-fault forwards. FIRST/MIDDLE expose only
 * queued descriptors: callers must not read/publish their GPU data or release
 * the underlying State/buffers before LAST completes. The descriptor is
 * borrowed until output_retire; GPU consumers must share its stream. */
lie_status lie_cuda_modelopt_flow_output(lie_cuda_modelopt_flow *,
    lie_cuda_modelopt_compute_args *,lie_error *);
lie_status lie_cuda_modelopt_flow_output_retire(lie_cuda_modelopt_flow *,lie_error *);
/* Deferred decode only, after output retirement. Commit submits the chosen
 * accepted prefix to the original replay/bank/window/history path and arms a
 * second completion. advance observes it and returns the flow to IDLE.
 * Discard leaves the logical State position/bank/history unchanged. Neither
 * operation is legal for prompt, whose GDN State changes during compute. */
lie_status lie_cuda_modelopt_flow_commit(lie_cuda_modelopt_flow *,uint32_t keep,lie_error *);
lie_status lie_cuda_modelopt_flow_discard(lie_cuda_modelopt_flow *,lie_error *);
lie_status lie_cuda_modelopt_flow_snapshot(lie_cuda_modelopt_flow *,
    lie_cuda_modelopt_flow_state *,lie_error *);
/* Checked cleanup. A live CUDA frontier is observed and refused until done;
 * a poisoned partial queue is drained before borrowed metadata is released.
 * The caller closes this flow before releasing any borrowed resource. */
lie_status lie_cuda_modelopt_flow_close(lie_cuda_modelopt_flow **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
