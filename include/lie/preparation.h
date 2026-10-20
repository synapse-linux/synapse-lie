/* SPDX-License-Identifier: MIT */
#ifndef LIE_PREPARATION_H
#define LIE_PREPARATION_H
#include "lie/executor.h"
#include <stdbool.h>
#include <string.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_PREPARATION_ABI 4u
#define LIE_PREPARATION_INFO_ABI 2u
typedef struct {
    uint32_t abi_version, struct_bytes;
    bool available, timing_valid;
    uint32_t tickets, io_outstanding;
    uint64_t owned_bytes, peak_owned_bytes, staged_bytes, peak_staged_bytes;
    uint64_t reader_owned_bytes, reader_output_bytes;
    uint64_t submitted, bound, consumed, discarded, io_failures;
    uint64_t prepared_bytes, consumed_bytes, discarded_bytes, observed_wait_ns;
    uint64_t reader_active_ns, owner_resume_ns, timed_reads;
    uint64_t read_calls, read_bytes, cache_hits;
} lie_preparation_info;
static inline void lie_preparation_info_init(lie_preparation_info *i) {
    if (i) { memset(i, 0, sizeof(*i)); i->abi_version=LIE_PREPARATION_INFO_ABI; i->struct_bytes=sizeof(*i); }
}
/* Optional model capability, queried and called only by the existing owner.
 * No numerical forward may occur in these callbacks. All calls are bounded
 * and nonblocking, including release/progress after cancellation or failure.
 * ready_fd is borrowed until model close. progress drains its notification
 * BEFORE inspecting authoritative completions, and reports all outstanding
 * tickets/storage (including released reads still retiring). A transition that
 * enables progress must notify that fd; the core never reads/closes it.
 *
 * submit copies everything needed from the immutable physical prefix. Tickets
 * are nonzero, unique for the model lifetime, and include sequence generation,
 * frontier and exact input identity in the provider's retained plan. Success
 * owns one ticket even when already ready. RESOURCE_LIMIT is a temporary full
 * queue, with no mutation/ticket; all other refusals are errors. No silent
 * fallback after successful admission of this capability.
 *
 * ready never consumes a ticket. bind validates the same sequence/frontier,
 * selects the prepared data for exactly the next synchronous prefill call,
 * and must reject stale plans. The core permits no intervening sequence
 * mutation. release follows that call (success or failure), or cancels pending
 * preparation, and detaches ALL sequence/input pointers before returning. It
 * retains independently owned buffers until their actual I/O completion.
 * Model close is called only after progress reports zero outstanding work.
 * Even on an I/O error, progress MUST update outstanding accurately and remain
 * callable for retirement. It reports failures from discarded reads too.
 * release always detaches borrowed pointers, including on an error return.
 * Cancellation is not an I/O completion. No per-request worker is allowed.
 */
typedef struct {
    uint32_t abi_version, struct_bytes;
    int ready_fd;
    lie_status (*submit)(lie_sequence *, const int32_t *, size_t, uint64_t *, lie_error *);
    lie_status (*ready)(lie_model *, uint64_t, bool *, lie_error *);
    lie_status (*bind)(lie_sequence *, uint64_t, lie_error *);
    lie_status (*release)(lie_model *, uint64_t, lie_error *);
    lie_status (*progress)(lie_model *, uint32_t *outstanding, lie_error *);
    /* Optional copied counters. Read-only; no clock or I/O progress. Observed
     * wait sums submit-to-completion-observation across reads, including owner
     * delay. It may overlap GPU work and is never added to phase/owner times.
     * Reader allocations exclude thread stacks and allocator/driver overhead;
     * reader_output_bytes is a borrow of staged bytes, not additional memory. */
    lie_status (*snapshot)(lie_model *, lie_preparation_info *, lie_error *);
    /* Optional one-chunk hint, issued only after the parent is ready and before
     * its numerical prefill. Copies the next immutable prefix and retains no
     * caller pointers. The provider derives history from the parent's copied
     * plan; it must not advance live state. A later submit promotes an exact
     * match after successful parent consumption. Nonconsumed parent release,
     * sequence mutation/close invalidate the hint and retain issued I/O until
     * completion. progress/snapshot include this storage even without a core
     * ticket. RESOURCE_LIMIT declines the hint without mutation; other errors
     * are fatal. No extra inference worker or unbounded speculative queue.
     * Hint I/O may overlap the current phase; the next demanded phase starts
     * at submit/promotion, not at hint creation. */
    lie_status (*lookahead)(lie_sequence *, uint64_t parent,
                            const int32_t *prefix, size_t count, lie_error *);
    /* Optional deferred-data binding. The provider validates the same copied
     * frontier as bind, but may select a pending read. Its numerical forward
     * must wait at the first actual row dependency and cannot consume partial
     * rows. The core still owns the ticket and releases it after forward. */
    lie_status (*bind_pending)(lie_sequence *, uint64_t, lie_error *);
} lie_preparation_api;
/* Caller initializes ABI/size. Unsupported leaves the destination unchanged.
 * A supported table is immutable for the model lifetime. This contract does
 * not imply GPU async execution or numerical qualification of a provider. */
lie_status lie_model_preparation(lie_model *, lie_preparation_api *, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
