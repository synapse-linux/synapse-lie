/* SPDX-License-Identifier: MIT */
#ifndef LIE_ROW_READER_H
#define LIE_ROW_READER_H
#include "lie/weight_decode.h"
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_ROW_READER_ABI 2u
#define LIE_ROW_READER_MAX_REQUESTS 8u
typedef struct lie_row_reader lie_row_reader;
typedef enum {
    LIE_ROW_OK,
    LIE_ROW_INVALID,
    LIE_ROW_LIMIT,
    LIE_ROW_PENDING,
    LIE_ROW_STALE,
    LIE_ROW_CANCELLED,
    LIE_ROW_IO,
    LIE_ROW_CLOSED
} lie_row_status;
typedef enum { LIE_ROW_DIRECT_AUTO, LIE_ROW_BUFFERED, LIE_ROW_DIRECT_REQUIRED } lie_row_io;
typedef enum { LIE_ROW_DEMAND, LIE_ROW_PREFETCH } lie_row_priority;
typedef struct {
    uint32_t abi_version, struct_bytes;
    int descriptor;
    uint64_t offset, rows;
    uint32_t elements, readers, requests;
    lie_weight_encoding encoding;
    lie_row_io io;
    size_t cache_bytes, max_rows, max_owned_bytes, max_output_bytes;
} lie_row_reader_options;
typedef struct {
    uint64_t instance, generation;
    uint32_t slot;
} lie_row_ticket;
typedef struct {
    uint64_t tag;
    size_t rows, elements;
    lie_row_status status;
    int io_errno;
    /* CLOCK_MONOTONIC timestamps. Zero means unavailable. submitted_ns is
     * after ID planning; ready_ns is before READY is published to the owner.
     * Neither timestamp measures host-to-device upload or GPU execution. */
    uint64_t submitted_ns, ready_ns;
} lie_row_completion;
typedef struct {
    uint32_t readers, active, ready;
    bool direct;
    size_t row_bytes, owned_bytes, peak_owned_bytes, output_bytes, peak_output_bytes;
    uint64_t submitted, completed, collected, cancelled, io_failures;
    uint64_t unique_rows, cache_hits, read_calls, read_bytes, wake_signals;
} lie_row_reader_info;
void lie_row_reader_options_init(lie_row_reader_options *);
/* Owns a reopened regular-file descriptor, encoded-row cache and a
 * resident bounded I/O pool. Defaults: up to32 readers, 8MiB encoded cache,
 * two tickets, 64MiB owned allocations, 128MiB borrowed output. Thread stacks
 * and caller allocations are excluded from owned_bytes. No per-request thread
 * or model forward. The caller keeps the backing bytes immutable for the
 * reader's lifetime. BF16/IQ4_NL conversion is byte preparation only.
 * Experimental LIE_ROW_RANDOM_ACCESS advises scattered access on this reader's
 * reopened descriptor only. Unsupported advice does not change I/O outcomes. */
lie_row_status lie_row_reader_create(const lie_row_reader_options *, lie_row_reader **);
/* Copies IDs; borrows disjoint output storage until collect or destroy returns.
 * Tokens/history/frontier identity belong to the caller's tag/retained plan;
 * the ticket additionally binds reader instance and slot generation. PREFETCH
 * cannot occupy the last admission slot; DEMAND wins queued dispatch. Already
 * issued reads are not preempted. Refusal preserves ticket and output bytes. */
lie_row_status lie_row_reader_submit(lie_row_reader *, const uint32_t *, size_t rows, float *,
                                     size_t capacity, lie_row_priority, uint64_t tag,
                                     lie_row_ticket *);
/* Authoritative completion; PENDING/STALE preserve the completion struct.
 * Borrowed floats can be partially written while pending: do not inspect them.
 * Exactly one collect
 * releases the borrow/reservation. A consumer using the buffer afterward (GPU
 * included) needs its own lifetime; collection is not a GPU completion. */
lie_row_status lie_row_reader_collect(lie_row_reader *, lie_row_ticket, lie_row_completion *);
/* Compatibility join, not a nonblocking core API. No forward is moved here. */
lie_row_status lie_row_reader_wait(lie_row_reader *, lie_row_ticket, lie_row_completion *);
lie_row_status lie_row_reader_cancel(lie_row_reader *, lie_row_ticket);
/* Eventfd wakeups coalesce; the queue/tickets are authoritative. Drain before
 * scanning pending tickets. The borrowed fd must never be closed by callers. */
int lie_row_reader_fd(const lie_row_reader *);
/* Immutable output geometry for reusable staging allocators. */
uint32_t lie_row_reader_elements(const lie_row_reader *);
uint32_t lie_row_reader_capacity(const lie_row_reader *);
/* Empty-reader admission, including transient ID/hash planning and borrowed
 * output limits. Does not reserve memory or inspect mutable queue state. */
bool lie_row_reader_admits(const lie_row_reader *, size_t rows);
lie_row_status lie_row_reader_drain(lie_row_reader *);
lie_row_status lie_row_reader_describe(lie_row_reader *, lie_row_reader_info *);
/* Exclusive retirement; no concurrent API callers. Cancels queued work and
 * joins issued reads before releasing their borrowed output. Failure retains
 * *reader and all storage needed by unjoined readers. An explicit retry resumes
 * after completed joins/releases, without replaying I/O. io_errno receives the
 * failed pthread return code or descriptor errno. Linux descriptor numbers are
 * not retried after close error because they may already have been reused.
 * A create failure may return a partial reader when its cleanup also fails.
 * Close it before releasing backing bytes. NULL owners close successfully. */
lie_row_status lie_row_reader_close(lie_row_reader **reader, int *io_errno);
/* No concurrent API callers on destroy. Cancels queued reads, joins only its
 * own pool, then retires buffers/cache/fd. Output borrows survive until return;
 * a kernel read already in progress can delay destruction. Legacy void wrapper
 * aborts on retirement error; selected owned callers use checked close. */
void lie_row_reader_destroy(lie_row_reader *);
#ifdef __cplusplus
}
#endif
#endif
