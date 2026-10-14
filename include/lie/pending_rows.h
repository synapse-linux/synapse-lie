/* SPDX-License-Identifier: MIT */
#ifndef LIE_PENDING_ROWS_H
#define LIE_PENDING_ROWS_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_PENDING_ROWS_ABI 1u
typedef struct lie_pending_rows lie_pending_rows;
typedef struct {
    uint32_t max_streams, max_rows, layers;
    size_t memory_budget_bytes;
} lie_pending_rows_options;
typedef struct { const lie_pending_rows *owner; uint64_t generation; } lie_pending_rows_ticket;
typedef struct { const lie_pending_rows *owner;uint64_t id,serial; } lie_pending_rows_saved;
typedef struct {
    uint32_t base,count,bank,detached;
    lie_pending_rows_saved saved;
} lie_pending_rows_replay;
typedef enum { LIE_PENDING_IDLE, LIE_PENDING_ACTIVE, LIE_PENDING_SEALED,
               LIE_PENDING_READY, LIE_PENDING_FAILED,
               LIE_PENDING_COMMITTING } lie_pending_rows_phase;
typedef enum {
    /* Every layer completed with successful numerical validation. */
    LIE_PENDING_EXECUTED,
    /* Caller proved no numerical operand/state access in any layer. */
    LIE_PENDING_SUPPRESSED,
    /* Failed/uncertain numerical work, including partial in-place folds. */
    LIE_PENDING_UNCERTAIN
} lie_pending_rows_outcome;
typedef struct { uint64_t id; uint32_t rows; } lie_pending_rows_input;
typedef struct {
    uint64_t id;
    uint32_t rows, base, pending_base, pending_count;
} lie_pending_rows_segment;
typedef struct {
    const lie_pending_rows_segment *segments;
    uint32_t streams, rows, layers, current_parity, preceding_rows;
} lie_pending_rows_view;
typedef struct {
    lie_pending_rows_phase phase;
    uint64_t generation, accepted_rounds;
    uint32_t registered_streams, pending_streams, streams, rows, layers_attempted;
    uint32_t current_parity, cancelled, holds;
    size_t storage_bytes;
} lie_pending_rows_status;
/* Shared C17 ownership for accepted prefix rows retained for next-round
 * replay. Device/model/HTTP independent; no numerical arithmetic, worker,
 * device event or wait. One bounded allocation at create, none per round.
 * Creator-thread only, including snapshots/cancellation. Caller owns every
 * state/scratch/table loan and proves actual device completion to complete.
 * This gate is distinct from output credits/confirmed tokens in lie_round. */
lie_status lie_pending_rows_plan(const lie_pending_rows_options *, size_t *, lie_error *);
lie_status lie_pending_rows_create(const lie_pending_rows_options *, lie_pending_rows **, lie_error *);
lie_status lie_pending_rows_snapshot(lie_pending_rows *, lie_pending_rows_status *, lie_error *);
/* Copy immutable creation options. No borrowed model/backend types. Error
 * storage for every operation is independent caller-owned memory. */
lie_status lie_pending_rows_configuration(lie_pending_rows *, lie_pending_rows_options *, lie_error *);
/* Backend descriptor/table owners pin this metadata allocation. A hold never
 * authorizes early acceptance or numerical completion; release only after
 * its own table/operand borrowers retire. Close refuses any outstanding hold. */
lie_status lie_pending_rows_hold(lie_pending_rows *, lie_error *);
lie_status lie_pending_rows_release(lie_pending_rows *, lie_error *);
/* Stable nonzero stream IDs must remain attached to the same model state.
 * Registration changes require IDLE. remove(discard_state=0) refuses pending
 * rows. discard_state=1 explicitly abandons that entire retired context;
 * caller must never read/reuse its pending numerical state afterwards. */
lie_status lie_pending_rows_add(lie_pending_rows *, uint64_t, lie_error *);
lie_status lie_pending_rows_remove(lie_pending_rows *, uint64_t, uint32_t discard_state, lie_error *);
/* IDLE accepted replay metadata only. Resident rows identify the preceding
 * bank (1-current_parity). Detached rows identify an external saved ticket;
 * base0/bankUINT32_MAX are deliberately not a DEVICE scratch address. */
lie_status lie_pending_rows_replay_info(lie_pending_rows *,uint64_t id,lie_pending_rows_replay *,lie_error *);
/* Transfer an accepted prefix's operand ownership to a caller-retained loan.
 * Caller has first successfully queued a complete exact bit-copy of ALL replay
 * planes/layers before any scratch overwrite, on the same ordered device queue.
 * This metadata operation performs no device copy, fold, wait or bank flip.
 * It never abandons accepted rows. Serial tickets never wrap; stale/foreign
 * restoration refuses. Detach has no per-call allocation. */
lie_status lie_pending_rows_replay_detach(lie_pending_rows *,uint64_t id,lie_pending_rows_saved *,lie_error *);
/* Caller has successfully queued the exact saved operands into the CURRENT
 * preceding bank at base before its future consumer, on the same ordered queue.
 * Entire resident range validation precedes mutation; it must not overlap any
 * other resident accepted prefix. Restores the original held count, with no
 * numerical fold/state publication. Retain saved DEVICE loans until ordered
 * retirement/completion. Partial device failure poisons/drains the enclosing
 * owner; do not try to repair an uncertain transfer by another forward. */
lie_status lie_pending_rows_replay_attach(lie_pending_rows *,lie_pending_rows_saved,uint32_t base,lie_error *);
/* Validate the entire cohort before mutation. Every registered stream with
 * pending rows must appear, or begin returns RESOURCE_LIMIT: two scratch banks
 * cannot preserve an omitted stream's old operands indefinitely. The backend
 * must first complete its replay, detach it to a retained exact operand loan,
 * or explicitly abandon its retired context;
 * never erase its accepted rows to admit peers. Rows are nonempty contiguous
 * chains and total <= max_rows. Input may not overlap owned storage/outputs.
 * Generation never wraps. A successful begin pins the immutable cohort until
 * completed acceptance/discard; all refusal outputs remain unchanged. A
 * selected detached stream must first restore its operands with attach. */
lie_status lie_pending_rows_begin(lie_pending_rows *, const lie_pending_rows_input *,
                                  uint32_t, lie_pending_rows_ticket *, lie_error *);
/* Immutable loan through accept/discard/close. pending_base+[0,count) indexes
 * the PRECEDING bank; current rows use base+[0,rows). Selected recurrent-bank
 * pointers stay with each model state, independently of scratch parity. */
lie_status lie_pending_rows_borrow(lie_pending_rows *, lie_pending_rows_ticket,
                                   lie_pending_rows_view *, lie_error *);
/* Call immediately before submitting a validated numerical layer. Strict
 * order 0..layers-1; attempted includes possible partial enqueue failures.
 * Cancellation refuses future layer attempts but cannot retire old work. */
lie_status lie_pending_rows_attempt(lie_pending_rows *, lie_pending_rows_ticket, uint32_t, lie_error *);
lie_status lie_pending_rows_cancel(lie_pending_rows *, lie_pending_rows_ticket, lie_error *);
/* Seal only after future submission has stopped and actual backend completion
 * has been recorded. Partial/cancelled rounds may seal. No bank publication. */
lie_status lie_pending_rows_seal(lie_pending_rows *, lie_pending_rows_ticket, lie_error *);
/* Caller must first observe completion/drain of ALL submitted work/consumers.
 * EXECUTED requires every layer attempted and successful final validation,
 * including preceding accepted folds and model candidate validation. SUPPRESSED
 * requires proof of no numerical reads/writes; it retains all preceding rows.
 * UNCERTAIN poisons the owner without deleting pending metadata. No rollback
 * or automatic replay of partially modified committed states is implied. */
lie_status lie_pending_rows_complete(lie_pending_rows *, lie_pending_rows_ticket,
                                     uint32_t outcome, lie_error *);
/* READY/EXECUTED only, not cancelled. Kept counts are immutable HOST I32 in
 * cohort order, in [0,segment.rows]. Full validation precedes mutation. This
 * mirrors original keep: prefix indices are global base+[0,kept), scratch
 * parity flips 1-cur even when every count is zero. No device state mutation.
 * Caller completes convolution/KV/history acceptance at the same frontier.
 * Refusals preserve counts, owner metadata and output loans. */
lie_status lie_pending_rows_accept(lie_pending_rows *, lie_pending_rows_ticket,
                                   const int32_t *, uint32_t, lie_error *);
/* Two-phase acceptance for an in-place numerical commit. READY/EXECUTED only,
 * not cancelled. Validate/copy HOST I32 kept counts into private bounded storage
 * before admitting commit. COMMITTING is irrevocable: direct cancellation,
 * discard, another prepare and close refuse it without mutation. Cancellation
 * of subsequent generation/output delivery remains a separate caller policy.
 * Bank parity/accepted prefixes do NOT change at preparation. Once admitted,
 * caller must complete/drain every commit producer/consumer and call finish;
 * failure cannot be handled as an ordinary discarded current window. */
lie_status lie_pending_rows_prepare_accept(lie_pending_rows *, lie_pending_rows_ticket,
                                          const int32_t *, uint32_t, lie_error *);
/* COMMITTING only, after actual completion/drain. success=1 publishes the
 * frozen prefixes/parity, even if caller HOST counts changed after preparation.
 * success=0 poisons while retaining preceding pending metadata; no rollback,
 * retry, bank publication or context reuse after an uncertain in-place commit.
 * No device access or implicit wait is performed by either acceptance API. */
lie_status lie_pending_rows_finish_accept(lie_pending_rows *, lie_pending_rows_ticket,
                                         uint32_t success, lie_error *);
/* After an ordered backend has queued the complete acceptance commit and its
 * completion proof, publish the frozen kept prefixes for a successor on that
 * same queue. The GPU result is still unsettled: the owner retains the ticket,
 * device loans and fault result, and must settle it after actual completion.
 * At most one queued acceptance is allowed. A successor may begin while it is
 * unsettled, but another acceptance must first settle the older ticket.
 * Failure poisons all dependent rounds; no rollback is attempted. */
lie_status lie_pending_rows_publish_queued_accept(lie_pending_rows *,lie_pending_rows_ticket,lie_error *);
lie_status lie_pending_rows_settle_queued_accept(lie_pending_rows *,lie_pending_rows_ticket,uint32_t success,lie_error *);
/* Zero when no GPU acceptance result remains outstanding. This is separate
 * from phase: IDLE may coexist with one queued acceptance. */
lie_status lie_pending_rows_queued_generation(lie_pending_rows *,uint64_t *,lie_error *);
/* READY only. EXECUTED clears preceding rows whose folds completed; SUPPRESSED
 * retains them. Never accepts current rows or flips parity. Cancellation by
 * itself does not permit this operation before device completion. */
lie_status lie_pending_rows_discard(lie_pending_rows *, lie_pending_rows_ticket, lie_error *);
/* IDLE or completed/drained FAILED only, external borrowers quiescent. An
 * IDLE detached replay loan refuses close; restore it or explicitly abandon
 * its retired context with remove(discard_state=1) after consumers retire.
 * No implicit device drain, cancellation, state discard or forced retirement. */
lie_status lie_pending_rows_close(lie_pending_rows **, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
