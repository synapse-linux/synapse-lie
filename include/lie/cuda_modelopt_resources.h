/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_RESOURCES_H
#define LIE_CUDA_MODELOPT_RESOURCES_H
#include "lie/cuda_modelopt_step.h"
#include "lie/cuda_modelopt_scratch.h"
#include "lie/cuda_qwen_buffers.h"
#include "lie/cuda_qwen_slots.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_MODELOPT_RESOURCES_ABI 3u
typedef struct lie_cuda_modelopt_resources lie_cuda_modelopt_resources;
typedef struct {
    uint32_t abi_version,struct_bytes,depth,prefill_rows,capacity,kv_bits;
    /* Internal State encoding: 0=BF16, 8=INT8, 4=INT4. External capacity
     * planning reports BF16 as 16 bits and must translate it at this ABI. */
    uint32_t compute_major,max_ends;
    uint64_t device_budget_bytes,pinned_budget_bytes;
    uint32_t prefill_fp8;
} lie_cuda_modelopt_resource_options;
typedef struct {
    lie_cuda_modelopt_resource_options options;
    lie_cuda_qwen_slots_layout state;
    lie_cuda_qwen_buffers_layout decode,prefill;
    lie_cuda_modelopt_scratch_layout decode_scratch,prefill_scratch;
    uint32_t decode_rows,fault_capacity;
    /* Peak includes a lazily created independent serial State. */
    uint64_t device_bytes,pinned_bytes;
} lie_cuda_modelopt_resource_layout;
typedef struct {
    const lie_cuda_modelopt_resources *owner;
    uint64_t generation;
} lie_cuda_modelopt_resource_ticket;
typedef struct {
    /* keep=0 defers decode commit until the sampled prefix is known. Prompt
     * always keeps the full chunk, matching forward.py::prefill_chunk. */
    uint32_t prefill,rows,context,end_count,last,logits,keep;
    uint32_t cut_row; /* 0=no interior kept point; otherwise 0<row<rows */
    lie_cuda_span cut_rec,cut_conv; /* one complete retained linear bank/window */
    const int32_t *tokens;
    lie_qwen_ple_pipeline *tables;
    lie_cuda_modelopt_layer_args *layers;
    uint32_t layer_capacity;
} lie_cuda_modelopt_window;
typedef struct {
    const lie_cuda_modelopt_resource_layout *layout;
    const lie_qwen_modelopt_text_weights *catalogue;
    const lie_cuda_qwen_slot_layout *state_layout;
    const lie_cuda_qwen_slot_view *state;
    lie_cuda_qwen_buffers_view buffers[2]; /* index 0 decode, 1 prefill */
    lie_cuda_modelopt_scratch_view scratch[2];
    lie_cuda_status_collect_args *faults;
    uint32_t *position; /* HOST State position, initialized to zero */
    void *stream;
} lie_cuda_modelopt_resource_view;
/* Post-cold-load serial TensorFold State, decode/prompt Buffers, numerical
 * scratch and durable GPU fault reduction. The original Engine creates its
 * decode Buffers before prompt Buffers and independent State. This owner
 * keeps that order, one allocator and one queue. The caller supplies the
 * loaded catalogue/weights separately. Numerical launches are prepared once
 * by this owner on the creator's CUDA device before a window is admitted.
 * No model forward, CPU fallback or GPU verification is implied by plan. */
lie_status lie_cuda_modelopt_resources_plan(const lie_qwen_modelopt_text_weights *,
    const lie_cuda_modelopt_text_weights *,const lie_cuda_modelopt_resource_options *,
    lie_cuda_modelopt_resource_layout *,lie_error *);
/* All allocations and their initialization are ordered on the supplied
 * creator-owned CUDA memory queue. Partial failure returns a poisoned,
 * closable nonnull owner. Cold weights and memory outlive the owner. */
lie_status lie_cuda_modelopt_resources_create(const lie_qwen_modelopt_text_weights *,
    const lie_cuda_modelopt_text_weights *,lie_cuda_memory *,
    const lie_cuda_modelopt_resource_options *,lie_cuda_modelopt_resources **,lie_error *);
/* TensorFold Engine.twin: the serial request has an independent State, but
 * shares weights, decode/prompt Buffers, scratch, fault collector and queue.
 * The second State is allocated only on the first serial request. Selection
 * requires no active window; callers must exclude direct consumers for the
 * entire serial request. Both State allocations count toward the peak plan. */
lie_status lie_cuda_modelopt_resources_select_serial(lie_cuda_modelopt_resources *,lie_error *);
lie_status lie_cuda_modelopt_resources_select_primary(lie_cuda_modelopt_resources *,lie_error *);
/* One active text window at a time. Retire only after all row, completion and
 * output borrowers have actually retired; the ticket alone is not a GPU
 * completion proof. The view exposes the same mutable State.cur/history that
 * the serial binder and commit require, without casting away const. */
lie_status lie_cuda_modelopt_resources_borrow(lie_cuda_modelopt_resources *,
    lie_cuda_modelopt_resource_view *,lie_cuda_modelopt_resource_ticket *,lie_error *);
/* TensorFold State.reset for a new text prompt: enqueue zeroes for recurrent,
 * convolution, PLE tail and scalar DEVICE fields on the owned queue; reset
 * HOST bank, n-gram history and position. Attention caches are deliberately
 * retained, as reset makes their old rows unreachable. The caller holds the
 * sole resource ticket, has retired prior consumers, and orders the next
 * forward on this queue. A partial enqueue poisons the resource owner. */
lie_status lie_cuda_modelopt_resources_reset(lie_cuda_modelopt_resources *,
    lie_cuda_modelopt_resource_ticket,lie_error *);
/* Same-State text-only TensorFold State.restore. The kept snapshot requires
 * its attention cache prefix still resident in this State. The caller holds
 * the exclusive ticket and orders subsequent forward work on this queue. */
lie_status lie_cuda_modelopt_resources_restore(lie_cuda_modelopt_resources *,
    lie_cuda_modelopt_resource_ticket,const lie_cuda_modelopt_kept_point *,lie_error *);
/* Copy accepted text KV/scale/index/FLOOR pooled rows between distinct States
 * sharing the same model, allocator and queue, then restore the kept State
 * snapshot. Both exclusive tickets remain held through the queued work; the
 * caller must have retired all other GPU consumers and qualified the point. */
lie_status lie_cuda_modelopt_resources_copy_prefix(lie_cuda_modelopt_resources *destination,
    lie_cuda_modelopt_resource_ticket destination_ticket,
    lie_cuda_modelopt_resources *source,
    lie_cuda_modelopt_resource_ticket source_ticket,
    const lie_cuda_modelopt_kept_point *,lie_error *);
/* Bind one complete step to this owner's real State/Buffers/scratch/faults.
 * `bind`, `step`, tokens and layer descriptors remain caller-owned
 * through flow completion. This prepares descriptors only; it submits no GPU
 * work. The table pipeline must be the cold-bound mapped ModelOpt pipeline. */
lie_status lie_cuda_modelopt_resources_step(lie_cuda_modelopt_resources *,
    lie_cuda_modelopt_resource_ticket,const lie_cuda_modelopt_window *,
    lie_cuda_modelopt_serial_bind *,lie_cuda_modelopt_step_args *,lie_error *);
lie_status lie_cuda_modelopt_resources_retire(lie_cuda_modelopt_resources *,
    lie_cuda_modelopt_resource_ticket,lie_error *);
lie_status lie_cuda_modelopt_resources_close(lie_cuda_modelopt_resources **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
