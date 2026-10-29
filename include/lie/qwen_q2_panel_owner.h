/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_Q2_PANEL_OWNER_H
#define LIE_QWEN_Q2_PANEL_OWNER_H
#include "lie/gpu_resources.h"
#include "lie/qwen_routed.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_QWEN_Q2_PANEL_OWNER_ABI 1u
#define LIE_QWEN_Q2_PANEL_MAX_SLOTS 48u
#define LIE_QWEN_Q2_PANEL_MAX_BORROWS 64u
/* Original Q2_K codes/scales/minima, including physical K768 padding. This
 * layout is a byte permutation, not a decoded or requantized weight cache. */
typedef struct {
    uint32_t abi_version, storage_type, m, logical_k, physical_k, experts;
    uint32_t panel_rows, panel_bytes, pack_grid, pack_threads;
    size_t source_bytes, mirror_bytes;
} lie_qwen_q2_panel_plan;
bool lie_qwen_q2_panel_plan_make(uint32_t storage_type, size_t m, size_t k,
    uint32_t experts, lie_qwen_q2_panel_plan *);
bool lie_qwen_q2_panel_plan_valid(const lie_qwen_q2_panel_plan *);
typedef struct lie_qwen_q2_panel_owner lie_qwen_q2_panel_owner;
typedef struct {
    uint32_t abi_version, struct_bytes, slots;
    uint64_t generation, mirror_budget;
    lie_host_allocator allocator;
} lie_qwen_q2_panel_options;
typedef struct {
    const void *source;
    size_t source_bytes;
    uint32_t storage_type, experts;
    size_t m, k;
    uint64_t generation;
} lie_qwen_q2_panel_source;
typedef struct {
    const void *source, *mirror;
    lie_qwen_q2_panel_plan plan;
    uint64_t generation;
} lie_qwen_q2_panel_view;
typedef struct {
    uint64_t generation, ticket;
    const lie_qwen_q2_panel_owner *owner;
} lie_qwen_q2_panel_borrow;
typedef struct {
    uint64_t generation, mirror_budget, allocated_bytes, ready_bytes;
    uint64_t pack_calls, reuse_hits, preparation_ns;
    uint32_t slots, ready_slots, borrowers;
    bool sealed, failed, closing, preparation_time_valid;
} lie_qwen_q2_panel_info;
typedef lie_status (*lie_qwen_q2_panel_enqueue)(void *context,
    const lie_qwen_q2_panel_source *, void *mirror,
    const lie_qwen_q2_panel_plan *, void *stream, lie_error *);
/* Creator-thread model owner, shared by bench/server. Takes an EMPTY child
 * resource root on success only. It must match the source root's device/queue.
 * Pins the source root until successful close; close this owner BEFORE that
 * root. The child accounts all mirror allocations, including partial failures.
 * No backend allocation, packing or device access occurs during open. */
lie_status lie_qwen_q2_panel_owner_open(lie_gpu_resources *source_root,
    lie_gpu_resources **mirror_root, const lie_qwen_q2_panel_options *,
    lie_qwen_q2_panel_owner **, lie_error *);
/* Model-load phase only, before seal/capture/borrow. Unsupported or over-budget
 * requests allocate nothing. Each slot binds one immutable source/generation;
 * repeating it returns the ready view without packing. No partial publication.
 * Any enqueue/allocation/drain failure is sticky: abort model construction,
 * close/drain the owner; never silently retry native inference after failure. */
lie_status lie_qwen_q2_panel_prepare(lie_qwen_q2_panel_owner *, uint32_t slot,
    const lie_qwen_q2_panel_source *, lie_qwen_q2_panel_enqueue, void *context,
    lie_qwen_q2_panel_view *, lie_error *);
/* Seal allows native fallback for unprepared slots and permanently disallows
 * further preparation/rebinding. Thus existing captured pointers cannot change. */
lie_status lie_qwen_q2_panel_seal(lie_qwen_q2_panel_owner *, lie_error *);
/* Keep a ticket for the ENTIRE executor/graph lifetime, not just enqueue.
 * Drop it only after graph destruction and every queue's last consumer retires.
 * The resource root refuses close/release while any ticket remains. Copies of
 * an already dropped ticket cannot reacquire a view or decrement borrowers. */
lie_status lie_qwen_q2_panel_acquire(lie_qwen_q2_panel_owner *,
    lie_qwen_q2_panel_borrow *, lie_error *);
lie_status lie_qwen_q2_panel_drop(lie_qwen_q2_panel_owner *,
    lie_qwen_q2_panel_borrow *, lie_error *);
/* Borrowed view; no preparation, allocation, device query or fallback enqueue.
 * Caller supplies the actual forward mode, not an inferred numerical row mode.
 * Target/shape eligibility is NOT a whole-model performance/default admission. */
lie_status lie_qwen_q2_panel_lookup(lie_qwen_q2_panel_owner *,
    const lie_qwen_q2_panel_borrow *, uint32_t slot, const void *source,
    const lie_qwen_routed_request *, uint32_t rows, bool ordinary_prefill,
    bool gfx1151_wave32, lie_qwen_q2_panel_view *, lie_error *);
lie_status lie_qwen_q2_panel_inspect(lie_qwen_q2_panel_owner *,
    lie_qwen_q2_panel_info *, lie_error *);
/* Refuses outstanding tickets. Failed drain/release retains the owner and
 * exact resources for close-only retry. Success releases mirrors, then unpins
 * the source root. Never destroys a graph or terminates a foreign workload. */
lie_status lie_qwen_q2_panel_close(lie_qwen_q2_panel_owner **, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
