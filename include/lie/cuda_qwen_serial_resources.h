/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_RESOURCES_H
#define LIE_CUDA_QWEN_SERIAL_RESOURCES_H
#include "lie/cuda_qwen_slots.h"
#include "lie/cuda_gdn.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_QWEN_SERIAL_RESOURCES_ABI 1u
typedef struct lie_cuda_qwen_serial_resources lie_cuda_qwen_serial_resources;
typedef struct {
    uint32_t abi_version,struct_bytes,capacity,depth,prefill_rows,kv_bits;
    uint64_t device_budget_bytes,pinned_budget_bytes,metadata_budget_bytes;
} lie_cuda_qwen_serial_resource_options;
typedef struct {
    lie_cuda_qwen_serial_resource_options options;
    lie_cuda_qwen_buffers_group_layout buffers;
    lie_cuda_qwen_slots_layout state;
    uint64_t device_bytes,pinned_bytes,metadata_bytes;
    uint32_t max_rows,twin;
} lie_cuda_qwen_serial_resource_layout;
typedef struct { const lie_cuda_qwen_serial_resources *owner;uint64_t generation; } lie_cuda_qwen_serial_resource_ticket;
typedef struct {
    const lie_cuda_qwen_serial_resource_layout *layout;
    lie_cuda_qwen_weights *weights;
    lie_cuda_qwen_slots *state_owner;
    const lie_cuda_qwen_slot_view *state;
    lie_cuda_qwen_buffers_view buffers[LIE_QWB_GROUP_COUNT];
    void *stream;
} lie_cuda_qwen_serial_resource_view;
typedef struct {
    uint32_t twin,children,borrowed,failed,closing;
    uint64_t generation,own_device_bytes,own_pinned_bytes,own_metadata_bytes;
    uint64_t reserved_device_bytes,reserved_pinned_bytes,reserved_metadata_bytes;
    uint64_t chain_submissions,replay_submissions;
} lie_cuda_qwen_serial_resource_status;
/* Exact selected world1 Engine storage: max(8,depth+1) decode/MTP rows,
 * moe_prefill=True for main decode, default False for MTP, separate prompt
 * buffers, and one independent State at full initial capacity. twin=1 plans
 * only a new State: main/prompt scratch is borrowed, mbuf and graphs absent.
 * The original model still determines whether that State has MTP caches.
 * Metadata only; excludes weights, numerical forward/graphs and runtime cost. */
lie_status lie_cuda_qwen_serial_resources_plan(const lie_qwen_mlx_config *,const lie_cuda_qwen_serial_resource_options *,uint32_t twin,lie_cuda_qwen_serial_resource_layout *,lie_error *);
/* Own original buf/mbuf/pbuf then State, on the existing model allocator and
 * queue. Creator/device only; all budgets checked before resource requests.
 * Partial initialization retains a poisoned closable owner. No new queue,
 * inference worker, completion bridge or CPU neural forward. */
lie_status lie_cuda_qwen_serial_resources_create(lie_cuda_qwen_weights *,lie_cuda_memory *,const lie_cuda_qwen_serial_resource_options *,lie_cuda_qwen_serial_resources **,lie_error *);
/* Original Engine.twin: independent full State; exact main/prompt buffers and
 * weights shared. Parent stays pinned until all twins close. The parent's
 * aggregate finite budgets admit every additional State before allocation. */
lie_status lie_cuda_qwen_serial_resources_twin(lie_cuda_qwen_serial_resources *,lie_cuda_qwen_serial_resources **,lie_error *);
/* Exactly one parent/twin may borrow shared mutable scratch at a time. This
 * checked generation is HOST ownership only, not GPU completion evidence.
 * Caller keeps all loans until actual same-queue consumers have retired. */
lie_status lie_cuda_qwen_serial_resources_borrow(lie_cuda_qwen_serial_resources *,lie_cuda_qwen_serial_resource_view *,lie_cuda_qwen_serial_resource_ticket *,lie_error *);
lie_status lie_cuda_qwen_serial_resources_retire(lie_cuda_qwen_serial_resources *,lie_cuda_qwen_serial_resource_ticket,lie_error *);
/* Actual original serial GDN primitive binding on the borrowed main buffer:
 * chain reads current State bank and writes its alternate plus saved operands.
 * replay uses exactly the accepted prefix; keeping the whole window submits
 * no replay. Prepared launch/guard belong to this same device/queue.
 * These calls do not project the layer, flip cur, shift windows, commit tokens,
 * sample or capture graphs. The dedicated forward/commit controller owns those
 * later operations. Failure poisons the owner while retaining its live ticket. */
lie_status lie_cuda_qwen_serial_resources_gdn_chain(lie_cuda_qwen_serial_resources *,lie_cuda_qwen_serial_resource_ticket,uint32_t layer,uint32_t rows,const lie_cuda_gdn_launch *,lie_cuda_span guard,lie_error *);
lie_status lie_cuda_qwen_serial_resources_gdn_replay(lie_cuda_qwen_serial_resources *,lie_cuda_qwen_serial_resource_ticket,uint32_t layer,uint32_t keep,const lie_cuda_gdn_launch *,lie_cuda_span guard,lie_error *);
/* All bytes are explicit reservations, including a partial failed twin;
 * they are not actual allocator segment use or physical memory-fit evidence. */
lie_status lie_cuda_qwen_serial_resources_snapshot(lie_cuda_qwen_serial_resources *,lie_cuda_qwen_serial_resource_status *,lie_error *);
/* No active shared scratch and, for the parent, no surviving twins. Releases
 * State/buffer holds before checked child close. Failed drain/free/unpin keeps
 * the owner, remaining resources and aggregate reservation for retry. */
lie_status lie_cuda_qwen_serial_resources_close(lie_cuda_qwen_serial_resources **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
