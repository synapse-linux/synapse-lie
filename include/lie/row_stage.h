/* SPDX-License-Identifier: MIT */
#ifndef LIE_ROW_STAGE_H
#define LIE_ROW_STAGE_H
#include "lie/row_reader.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_ROW_STAGE_ABI 2u
#define LIE_ROW_STAGE_MAX_SLOTS 4u
typedef struct lie_row_stage lie_row_stage;
/* Keys are copied data, never object pointers. Callers supply nonzero identities
 * and advance generation after restore/reset; revision binds the retained plan.
 * Exact row comparison is also mandatory, including hash collisions in tokens. */
typedef struct {
    uint64_t model, sequence, generation, revision;
    uint32_t begin, end;
} lie_row_stage_key;
typedef struct {
    uint32_t abi_version, struct_bytes, slots;
    size_t max_bytes;
    lie_row_reader *reader; /* Borrowed until stage destruction completes. */
} lie_row_stage_options;
typedef struct {
    const float *values;
    const uint32_t *rows;
    size_t count, elements;
} lie_row_stage_view;
typedef struct {
    uint32_t active, pending, ready, claimed;
    size_t owned_bytes,
        peak_owned_bytes; /* Reserved bytes, not RSS; peak includes allocation attempts. */
    uint64_t submitted, consumed, discarded, io_failures;
    /* Sum over completed stage reads, including cancelled/error outcomes.
     * reader_active_ns includes queue dispatch and row preparation. The owner
     * lag ends when it collects the completion; neither is GPU time. */
    uint64_t reader_active_ns, owner_resume_ns, timed_reads;
    bool timing_valid;
} lie_row_stage_info;
void lie_row_stage_options_init(lie_row_stage_options *);
/* Single-owner C17 staging; the reader alone uses I/O threads. No model forward
 * or session mutation. Default two slots and64MiB, including copied IDs/F32 and
 * pool metadata; low-level reader storage/thread stacks are accounted separately.
 * Reader capacity must be at least slots+1. Stage tickets belong exclusively
 * to this pool: callers must not collect/cancel them through the raw reader.
 * Optional stage reads use PREFETCH priority, preserving a direct-demand slot. */
lie_row_status lie_row_stage_create(const lie_row_stage_options *, lie_row_stage **);
lie_row_status lie_row_stage_submit(lie_row_stage *, const lie_row_stage_key *, const uint32_t *,
                                    size_t count, lie_row_ticket *);
/* Poll collects underlying I/O exactly once, retaining staged bytes afterward.
 * Cancelled/discarded tickets are stale to consumers even while I/O retires. */
lie_row_status lie_row_stage_poll(lie_row_stage *, lie_row_ticket, int *io_errno);
/* Claim checks every key field and row ID. Refusal preserves view and state.
 * A successful claim retains the read-only view until release/destroy. Caller
 * must retire all consumers, including GPU use, before release or destroy. */
lie_row_status lie_row_stage_claim(lie_row_stage *, lie_row_ticket, const lie_row_stage_key *,
                                   const uint32_t *, size_t count, lie_row_stage_view *);
/* Owner-only deferred copy into a retained buffer. The full-copy entry
 * requires every row. The next-copy entry requires the exact next rows of
 * the same prepared ticket; more reports whether rows will remain after
 * successful completion. Refusal preserves the borrow and more. */
lie_row_status lie_row_stage_copy_start(lie_row_stage *, lie_row_ticket,
    const lie_row_stage_key *, const uint32_t *, size_t count, float *, size_t elements);
lie_row_status lie_row_stage_copy_start_next(lie_row_stage *, lie_row_ticket,
    const lie_row_stage_key *, const uint32_t *, size_t count, float *, size_t elements, bool *more);
/* finish(false) never waits. A successful finish detaches the output and
 * copies only successful data. The ticket retires after the last slice or
 * an I/O failure. A pending/refused finish preserves the output borrow.
 * No worker writes output. finish(true) is for the synchronous consumer. */
lie_row_status lie_row_stage_copy_finish(lie_row_stage *, lie_row_ticket,
                                        bool wait, lie_row_completion *);
/* READY/CLAIMED retires immediately. PENDING latches cancellation and returns
 * PENDING; the pool owns storage until reap observes the actual completion.
 * No borrowed sequence/session object is needed for draining a discarded plan. */
lie_row_status lie_row_stage_release(lie_row_stage *, lie_row_ticket);
/* Collect discarded requests without blocking. Underlying I/O failure is
 * reported even after cancellation; *io_errno names the first newly seen one. */
lie_row_status lie_row_stage_reap(lie_row_stage *, int *io_errno);
lie_row_status lie_row_stage_describe(const lie_row_stage *, lie_row_stage_info *);
/* Immutable limits for admission before enabling a preparation capability.
 * max_rows includes copied IDs/F32 and metadata, assuming an empty pool. */
size_t lie_row_stage_max_rows(const lie_row_stage *);
bool lie_row_stage_uses_reader(const lie_row_stage *, const lie_row_reader *);
/* Includes discarded storage still owned by an issued read. Observation only;
 * false after release/reap retires the actual request, not at cancellation. */
bool lie_row_stage_retained(const lie_row_stage *, lie_row_ticket);
/* Final compatibility drain, may wait for issued reads. Retire claimed GPU
 * consumers first. Destroy this pool BEFORE destroying its borrowed reader. */
/* Checked variant preserves *stage if a reader ticket cannot be retired.
 * No concurrent API calls or live claimed GPU consumer. Completed slots are
 * not waited/collected twice on retry. Read IO/CANCELLED completions are final
 * outcomes and release their borrow; a protocol/ownership refusal retains it. */
lie_row_status lie_row_stage_close(lie_row_stage **stage);
void lie_row_stage_destroy(lie_row_stage *);
#ifdef __cplusplus
}
#endif
#endif
