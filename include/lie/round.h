/* SPDX-License-Identifier: MIT */
#ifndef LIE_ROUND_H
#define LIE_ROUND_H
#include "lie/flow.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Shared C17 credit gate for a complete numerical window. HTTP/model/Python
 * independent. No threads, waits or numerical policy are created here.
 * Creator owns begin/accept/pump/fail/finish. Clients use the borrowed flow's
 * demand/output APIs. Destroy requires externally established quiescence.
 * A verified window may exceed current demand: at most quantum-1 confirmed
 * tokens remain staged, and another GPU step is refused until they drain.
 * This preserves the original numerical window rather than shrinking MTP. */
typedef struct lie_round lie_round;
#define LIE_ROUND_MAX_TOKENS 64u
typedef struct {
    lie_flow *flow; /* Borrowed; must outlive this gate and all its calls. */
    uint32_t quantum, vocabulary;
    size_t memory_budget_bytes;
} lie_round_options;
typedef struct {
    uint64_t dispatched_steps, empty_steps, confirmed_tokens, published_tokens;
    uint32_t staged_tokens, in_flight, finishing;
    size_t storage_bytes;
} lie_round_info;
size_t lie_round_storage(void);
lie_flow_status lie_round_create(const lie_round_options *, lie_round **);
/* Nonblocking. Successful begin wins the flow's dispatch gate. WOULD_BLOCK
 * means no GPU work may begin. Drain the flow WORK_READY fd before retrying;
 * its single drain owner is the device producer, not a second reactor. */
lie_flow_status lie_round_begin(lie_round *);
/* Incremental confirmed output while a numerical window remains active.
 * Preserves early first-token publication before subsequent draft work. The
 * whole window's confirmed total remains bounded by quantum. Device lifetime
 * stays pinned until complete; emit never waits for credits or shrinks MTP. */
lie_flow_status lie_round_emit(lie_round *, const int32_t *, uint32_t);
/* After the actual numerical window completed. Publishes already prepared
 * terminal metadata, refunds a no-output reservation and retires the pin.
 * Final staged confirmed tokens still require output credits. */
lie_flow_status lie_round_complete(lie_round *, int finish);
/* Only after the numerical window completed. All supplied IDs must already
 * be confirmed, not proposals. Validates the entire bounded span before any
 * publication. Invalid input retains the running loan; fail after completion.
 * Publish terminal metadata BEFORE accept(finish=1) or finish(). */
lie_flow_status lie_round_accept(lie_round *, const int32_t *, uint32_t, int finish);
/* Flush staged confirmed output without another numerical step. */
lie_flow_status lie_round_pump(lie_round *);
lie_flow_status lie_round_finish(lie_round *);
/* Completed or undispatched work only; never an asynchronous GPU abort. */
lie_flow_status lie_round_fail(lie_round *, int error_code);
/* Safe cross-thread copy. Counts confirmed output independently of delivery. */
lie_flow_status lie_round_snapshot(lie_round *, lie_round_info *);
/* Does not destroy the borrowed flow. Refuses active work/staged output and
 * an ACTIVE flow. Terminal flow loans remain owned by their consumers. */
lie_flow_status lie_round_destroy(lie_round **);
#ifdef __cplusplus
}
#endif
#endif
