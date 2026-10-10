/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_GDN_H
#define LIE_CUDA_QWEN_GDN_H
#include "lie/cuda_gdn_cycle.h"
#include "lie/cuda_qwen_buffers.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_QWEN_GDN_ABI 1u
typedef struct lie_cuda_qwen_gdn lie_cuda_qwen_gdn;
typedef struct {
    uint32_t abi_version,struct_bytes,max_streams,max_rows;
    uint64_t device_budget_bytes,pinned_budget_bytes,metadata_budget_bytes;
} lie_cuda_qwen_gdn_options;
typedef struct {
    lie_pending_rows_options core;
    lie_cuda_gdn_cycle_fields_sizes fields;
    uint32_t nk,nv;
    uint64_t fixed_device_bytes,transient_y_max_bytes,pinned_bytes,metadata_bytes;
} lie_cuda_qwen_gdn_sizes;
typedef struct {
    lie_pending_rows *core;lie_cuda_gdn_cycle *cycle;
    lie_cuda_gdn_cycle_fields fields;
    void *stream;
} lie_cuda_qwen_gdn_view;
typedef struct { uint32_t holds,failed,closing,owned_allocations; } lie_cuda_qwen_gdn_status;
/* Original gdn_multi.Scratch: five separate empty Q/K/V/G/beta allocations,
 * all admitted decode rows and both per-layer replay banks. P/OUT/XS are
 * borrowed from the original group's DECODE role. Y and all three DEVICE table
 * fields have no startup allocation. Table capacities remain in fields.bytes;
 * fixed_device_bytes covers only the five Scratch tensors. Whole DEVICE budget
 * admits fixed storage, two simultaneous round-table sets and one exact-row
 * transient Y.
 * pinned_bytes includes private controls and a conservative retained default
 * power-of-two/LIFO cache ceiling (three blocks per bin); no physical-fit claim. */
lie_status lie_cuda_qwen_gdn_plan(const lie_qwen_mlx_config *,const lie_cuda_qwen_gdn_options *,lie_cuda_qwen_gdn_sizes *,lie_error *);
/* Uses/pins the group's same native allocator and compute queue. Whole budgets
 * precede backend work. Partial construction returns a retained poisoned owner.
 * Y's actual factory is the shared native allocator, after front and before
 * tree, with exact current-row bytes; retirement follows successful back.
 * Round I32 then I64 use exact logical pinned/DEVICE factories and nonblocking
 * copies. Actual completion returns HOST blocks to their exact-size LIFO bins;
 * DEVICE tables remain until acceptance/discard. Counts acquire at commit. */
lie_status lie_cuda_qwen_gdn_create(const lie_qwen_mlx_config *,const lie_cuda_qwen_gdn_options *,lie_cuda_memory *,lie_cuda_qwen_buffers_group *,lie_cuda_qwen_gdn **,lie_error *);
/* Hold pins all buffers, metadata, factory context and queue. Caller registers
 * stable states and uses the shared core and primary cycle for a complete
 * cohort. A second private cycle owns distinct round controls and can be
 * selected by a later collective binding. Release
 * only after all actual GPU/I/O borrowers retire; counters are not completion. */
lie_status lie_cuda_qwen_gdn_hold(lie_cuda_qwen_gdn *,lie_cuda_qwen_gdn_view *,lie_error *);
lie_status lie_cuda_qwen_gdn_release(lie_cuda_qwen_gdn *,lie_error *);
lie_status lie_cuda_qwen_gdn_snapshot(lie_cuda_qwen_gdn *,lie_cuda_qwen_gdn_status *,lie_error *);
/* No outstanding holds. Active/ready cycles refuse close; failed cycles drain
 * and retire Y/tables through their existing frontier. Cached pinned backing
 * is freed only after completed consumers/drain. Checked drain/retire/unpin
 * failures retain remaining resources and group/allocator pins. */
lie_status lie_cuda_qwen_gdn_close(lie_cuda_qwen_gdn **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
