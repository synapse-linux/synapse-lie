/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_NUCLEUS_FLOW_H
#define LIE_CUDA_NUCLEUS_FLOW_H
#include "lie/cuda_nucleus_mass.h"
#include "lie/cuda_nucleus_shares.h"
#include "lie/cuda_completion.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_NUCLEUS_FLOW_ABI 1u
typedef struct lie_cuda_nucleus_flow lie_cuda_nucleus_flow;
typedef enum {
    LIE_NUCLEUS_FLOW_IDLE=0,LIE_NUCLEUS_FLOW_SHARD=1,LIE_NUCLEUS_FLOW_PACKET=2,
    LIE_NUCLEUS_FLOW_READY=3,LIE_NUCLEUS_FLOW_FAILED=4
} lie_cuda_nucleus_flow_phase;
typedef struct {const lie_cuda_nucleus_flow *owner;uint64_t generation;} lie_cuda_nucleus_flow_ticket;
typedef struct {
    uint32_t abi_version,struct_bytes,physical_vocabulary;
    size_t metadata_budget_bytes;
    lie_cuda_nucleus_mass_args mass;
    lie_cuda_nucleus_shares_args shortlist,whole_shard;
    lie_cuda_completion *completion; /* Borrowed existing IDLE bridge/queue. */
    lie_cuda_span host_status; /* Borrowed pinned U32 checked guard readback. */
} lie_cuda_nucleus_flow_options;
typedef struct {
    lie_cuda_nucleus_mass_sizes mass;
    lie_cuda_nucleus_shares_sizes shares[2];
    lie_nucleus_options draw;
    size_t owner_bytes,metadata_bytes;
} lie_cuda_nucleus_flow_sizes;
typedef struct {
    lie_cuda_nucleus_flow_phase phase;
    uint32_t rows,width,count,retries,needs_drain;
    uint64_t generation,frontiers,draws,samples;
} lie_cuda_nucleus_flow_status;
/* Pure admission metadata and complete two-frame lifetime/budget validation.
 * Original one_rank unmapped nucleus_rows: initial count1024, retry countwidth.
 * Scaled/mass/guard bindings match the mass producer exactly; both shares
 * frames are admitted BEFORE any submission. Dead GPU mass temporaries may be
 * reused after the mass producer on the same ordered queue. Logits, scaled,
 * mass and guard remain protected; HOST roles cannot overwrite queued GPU data.
 * Shortlist/whole-shard workspace can be reused across retired frames.
 * Caller retains all borrowed loans, completion and queue through checked
 * close. This entry allocates/reads no payload and touches no CUDA resource. */
lie_status lie_cuda_nucleus_flow_plan(const lie_cuda_nucleus_flow_options *,lie_cuda_nucleus_flow_sizes *,lie_error *);
/* Allocates only bounded HOST control/draw storage at admission. Validates
 * existing queue identity/IDLE state and BOTH compiled SDK bindings. Creates
 * no stream/event/worker or GPU allocation. Creator/current-device use only.
 * Existing bridge is exclusively borrowed; other consumers cannot arm it or
 * mutate queued loans until this owner releases its phase. */
lie_status lie_cuda_nucleus_flow_create(const lie_cuda_nucleus_flow_options *,lie_cuda_nucleus_flow **,lie_error *);
/* IDLE-only rebind to another preadmitted shape/loan set. Exact component/SDK
 * validation precedes replacement; rows/candidates/physical vocabulary cannot
 * exceed creation capacity. Reuses owned draw/pick storage and the SAME
 * completion/queue/device. No query/allocation/submission or RNG advancement.
 * Caller has retired previous loans; refusal preserves the idle binding. */
lie_status lie_cuda_nucleus_flow_bind_idle(lie_cuda_nucleus_flow *,const lie_cuda_nucleus_flow_options *,lie_error *);
/* Original mass -> shortlist prefix -> guard D2H -> existing completion.
 * Positions are borrowed immutable until take/abort/close; sampling is copied.
 * No hot allocation/query/worker/wait, State mutation or token publication.
 * SDK/metadata/configuration refusals precede mass submission. Submission
 * failure retains owner and every loan for checked abort/retirement. */
lie_status lie_cuda_nucleus_flow_begin(lie_cuda_nucleus_flow *,const uint64_t *,const lie_sampling *,double,lie_cuda_nucleus_flow_ticket *,lie_error *);
/* Nonblocking observe of the exact existing completion ticket. Only checked
 * readiness advances shard->packet->HOST view/draw; timer/notice alone cannot.
 * Uncovered rows retry the ENTIRE stream at original max(HOST widths), reuse
 * scaled/mass, and repeat both original transfer frontiers. All phases use one
 * bridge/event/queue; no new completion object. ready1 means staged picks only,
 * ready0 retains them. Invalid/error returns preserve caller ready. */
lie_status lie_cuda_nucleus_flow_observe(lie_cuda_nucleus_flow *,lie_cuda_nucleus_flow_ticket,uint32_t *,lie_error *);
/* Atomic HOST result copy only after READY, with stale-ticket/alias checks.
 * No accepted ModelState, grammar, emission or client publication is added. */
lie_status lie_cuda_nucleus_flow_take(lie_cuda_nucleus_flow *,lie_cuda_nucleus_flow_ticket,lie_nucleus_pick *,uint32_t,lie_error *);
lie_status lie_cuda_nucleus_flow_snapshot(lie_cuda_nucleus_flow *,lie_cuda_nucleus_flow_status *,lie_error *);
int lie_cuda_nucleus_flow_fd(const lie_cuda_nucleus_flow *,unsigned);
/* Fault/cancellation retirement only: checked drain of THIS borrowed queue,
 * retirement of any active bridge ticket, retained on drain errors. Owner
 * stays failed; no reuse/reset of a poisoned bridge or accepted ModelState. */
lie_status lie_cuda_nucleus_flow_abort(lie_cuda_nucleus_flow *,lie_error *);
/* IDLE/READY or checked-retired FAILED only. Frees own HOST objects, never the
 * borrowed bridge/queue/device/HOST buffers. Pending work refuses release. */
lie_status lie_cuda_nucleus_flow_close(lie_cuda_nucleus_flow **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
