/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_REQUEST_POLICY_H
#define LIE_QWEN_REQUEST_POLICY_H
#include "lie/memory_gate.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_QWEN_REQUEST_POLICY_ABI 1u
typedef struct lie_qwen_request_policy lie_qwen_request_policy;
typedef struct {
    uint32_t abi_version,struct_bytes,slots,kept,first,step,depth;
    uint64_t room_bytes,reserve_bytes,memory_budget_bytes;
} lie_qwen_request_policy_options;
typedef struct {
    uint32_t capacity,limit,position,mtp_length;
    uint64_t accounted_bytes;
} lie_qwen_request_policy_view;
typedef enum { LIE_QWEN_REQUEST_SLOT_FREE,LIE_QWEN_REQUEST_SLOT_RESERVED,LIE_QWEN_REQUEST_SLOT_FILLING,
               LIE_QWEN_REQUEST_SLOT_LIVE,LIE_QWEN_REQUEST_SLOT_RETIRED } lie_qwen_request_slot_phase;
typedef struct {
    lie_qwen_request_slot_phase phase;
    uint32_t drafts,done,waiting;
    uint64_t stream_id;
} lie_qwen_request_slot_status;
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_memory_gate_live live; /* Optional original available+reserved-allocated. */
    lie_status (*observe)(void *,uint32_t,lie_qwen_request_policy_view *,lie_error *);
    lie_status (*bytes)(void *,uint32_t,uint32_t,uint64_t *,uint64_t *,lie_error *);
    lie_status (*resize)(void *,uint32_t,uint32_t,lie_error *);
    lie_status (*reset)(void *,uint32_t,lie_error *);
    void (*drop_kept)(void *,uint32_t);
    void (*ended)(void *,uint32_t,uint64_t);
    lie_status (*empty)(void *,lie_error *); /* NULL on a backend without CUDA. */
} lie_qwen_request_policy_ops;
typedef struct {
    lie_memory_gate_status gate;
    uint32_t slots,free_slots,kept_entries;
    uint64_t metadata_bytes;
} lie_qwen_request_policy_status;
/* Model/platform-neutral original cache policy; no numerical model forward,
 * allocator, worker or wait. The caller creates all backend buffers/slots and
 * captures room BEFORE construction. Initial slot caches are not gate-held.
 * Operations/context are copied/borrowed until close. Each callback executes
 * on the creator; it may snapshot, never recursively mutate/close the policy.
 * Backend reset/resize must enforce actual retired GPU/I/O/state loans. Cohort
 * room decisions belong between rounds, not arbitrary in-flight callbacks.
 * observe.accounted_bytes means State.cache_bytes(), including a model head,
 * not partial payload, reserved pool bytes or total physical memory.
 * bytes returns total cache and one-layer bytes at the requested capacity.
 * Backend slots start at min(first,limit), with strictly positive limit.
 * Failed resize must leave observe usable for original exception accounting;
 * successful resize publishes its requested capacity and accounted geometry.
 * drop_kept/ended update borrowed model prefix/request metadata, no waits. */
/* Exact total of both owned allocations, excluding allocator bookkeeping.
 * Plan performs no callback/allocation and preserves *out on refusal. */
lie_status lie_qwen_request_policy_plan(const lie_qwen_request_policy_options *,uint64_t *,lie_error *);
lie_status lie_qwen_request_policy_create(const lie_qwen_request_policy_options *,const lie_qwen_request_policy_ops *,void *,lie_qwen_request_policy **,lie_error *);
lie_status lie_qwen_request_policy_snapshot(lie_qwen_request_policy *,lie_qwen_request_policy_status *,lie_error *);
lie_status lie_qwen_request_policy_slot(lie_qwen_request_policy *,uint32_t,lie_qwen_request_slot_status *,lie_error *);
/* Request metadata only. LIVE/FILLING are busy, including done entries until
 * finish. Stream IDs may start at0, but must be unique across busy slots.
 * RESERVED is the admitted slot before it joins the filling list. */
lie_status lie_qwen_request_policy_set_slot(lie_qwen_request_policy *,uint32_t,const lie_qwen_request_slot_status *,lie_error *);
/* Exact ordered kept-slot references from the model prefix owner. Repeated
 * references to a slot are valid; eviction drops all references to that slot.
 * Prefix validity, snapshots and longest-prefix selection remain model-owned. */
lie_status lie_qwen_request_policy_set_kept(lie_qwen_request_policy *,const uint32_t *,uint32_t,lie_error *);
/* Last-in first-out free-slot selection. Failure preserves *slot. */
lie_status lie_qwen_request_policy_acquire(lie_qwen_request_policy *,uint32_t *,lie_error *);
/* No-room is OK with accepted0. Rounding/clipping, oldest idle kept eviction,
 * keep/protect exclusion, alone bypass, failure accounting and empty ordering
 * follow original _grow. protect=UINT32_MAX means no protected slot. */
lie_status lie_qwen_request_policy_grow(lie_qwen_request_policy *,uint32_t,uint64_t needed,uint32_t alone,uint32_t protect,uint32_t *accepted,lie_error *);
/* Original _shrink, including explicit same-size force resize. Does not
 * change request/free metadata; finish and eviction make that transition. */
lie_status lie_qwen_request_policy_shrink(lie_qwen_request_policy *,uint32_t,uint32_t force,lie_error *);
/* Original finish: a kept slot remains retained; otherwise reset/shrink once
 * and append to the free stack. Already free slots are not shrunk twice. */
lie_status lie_qwen_request_policy_finish(lie_qwen_request_policy *,uint32_t,lie_error *);
/* Original oldest-first _make_room; after terminating a blocked newest stream
 * re-evaluates the surviving cohort. Output is a borrowed immutable index list
 * through the next policy mutation/close; it follows actual termination order.
 * On callback failure outputs are unchanged; completed mutations/counters
 * remain authoritative and are never rolled back or silently retried. */
lie_status lie_qwen_request_policy_make_room(lie_qwen_request_policy *,const uint32_t **,uint32_t *,lie_error *);
/* Original nonnegative count clipping: at least1, at most capacity-prompt-depth-1.
 * Invalid prompt/depth leaves *actual unchanged. Pure C17, no backend call. */
lie_status lie_qwen_request_policy_output_limit(uint32_t capacity,uint32_t prompt,uint32_t depth,uint32_t requested,uint32_t *actual,lie_error *);
/* Metadata retirement only; caller owns backend allocation/state/request loans.
 * Does not invoke reset/resize/drain, close the backend or free live buffers. */
lie_status lie_qwen_request_policy_close(lie_qwen_request_policy **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
