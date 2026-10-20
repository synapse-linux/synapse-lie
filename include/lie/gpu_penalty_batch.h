/* SPDX-License-Identifier: MIT */
#ifndef LIE_GPU_PENALTY_BATCH_H
#define LIE_GPU_PENALTY_BATCH_H
#include "lie/gpu_resources.h"
#include "lie/gpu_selection.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed registrations in the executor's C17 resource root. Initialize to
 * zero; never copy across roots or reuse after root retirement. No new SDK
 * owner. Creator-thread, nonreentrant; root serializes its queue. */
typedef struct {
    lie_gpu_resources *root;
    lie_sampling_penalty *host, *device;
    size_t capacity;
    bool busy;
    lie_status submit_status, drain_status;
} lie_gpu_penalty_workspace;
typedef struct {
    /* Histories are sorted/unique and borrowed until the next advance.
     * The context is an isolated tentative sampler: committed state/RNG and
     * grammar must not change. Advance accepts a conditional draft only. */
    lie_status (*history)(void *, const lie_sampling_penalty **, size_t *, lie_error *);
    lie_status (*advance)(void *, uint32_t, lie_error *);
    /* Upload, numerical launch and download only. The C17 owner always drains
     * after this callback, including failure, before host staging is reusable.
     * Callbacks do not throw or mutate/reenter the workspace/resource root. */
    lie_status (*submit)(void *, const lie_sampling_penalty *, size_t,
        lie_gpu_greedy_penalty_rows, uint32_t, lie_error *);
} lie_gpu_penalty_batch_operations;
/* At most seven verification rows. Bound rows*(initial_unique+rows-1), inline
 * offsets and byte arithmetic before allocation. Pinned/device growth is
 * charged to the existing root, including old/new overlap; packet cap64MiB.
 * Root retains every failed/partial allocation for checked close. Refusal may
 * change capacity or unpublished staging but never submits partial histories.
 * Empty histories permit NULL device/host spans with all offsets zero.
 * Drafts contain exactly rows conditional IDs; only rows-1 are accepted here.
 * The final stream drain runs even after upload/launch/download failure.
 * Diagnostics retain both statuses; failed drain keeps workspace busy and
 * registrations alive until the root's checked retirement. No graph capture. */
lie_status lie_gpu_penalty_batch_run(lie_gpu_resources *, lie_gpu_penalty_workspace *,
    uint32_t rows, uint32_t vocabulary, size_t initial_unique,
    const uint32_t *drafts, const lie_gpu_penalty_batch_operations *, void *, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
