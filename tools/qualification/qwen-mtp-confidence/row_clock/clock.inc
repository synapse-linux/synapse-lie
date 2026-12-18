/* SPDX-License-Identifier: MIT */
/* Test-only insertion into one pinned row reader. C1, one reader pool.
 * A claim belongs to one worker. Issue, return and publication use the
 * existing mutex. Format records after all workers have retired. */
#include <inttypes.h>

typedef struct {
    uint64_t generation, worker, first, n;
    uint64_t claim, start, end, returned;
    uint64_t reads, bytes, read_ns, longest_ns, longest_start;
} clock_batch;

typedef struct {
    uint64_t submitted, rows, jobs, copies, finalize, begin_copy, end_copy, ready, collected;
} clock_ticket;

static clock_ticket tickets[257];
static clock_batch spans[12288];
static size_t ticket_count, span_count;
static _Atomic uint64_t pool_id;
static _Thread_local clock_batch *current_batch;

static void clock_report(void) {
    for (size_t i = 0; i < ticket_count; ++i) {
        const clock_ticket *t = tickets + i;
        fprintf(stderr, "G01_TICKET [%zu,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "]\n",
                i+1, t->rows, t->jobs, t->copies, t->submitted, t->finalize, t->begin_copy,
                t->end_copy, t->ready, t->collected);
    }
    for (size_t i = 0; i < span_count; ++i) {
        const clock_batch *b = spans + i;
        fprintf(stderr, "G01_BATCH [%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "]\n",
                b->generation, b->worker, b->first, b->n, b->claim, b->start, b->end,
                b->returned, b->reads, b->bytes, b->read_ns, b->longest_ns, b->longest_start);
    }
}

/* Only the diagnostic process owns this state. Refuse a second pool. */
static void clock_submit(lie_row_reader *r, request *q) {
    uint64_t empty = 0;
    if (atomic_compare_exchange_strong(&pool_id, &empty, r->instance)) {
        if (atexit(clock_report)) abort();
    }
    if (r->instance != pool_id || q->generation != ticket_count+1 ||
        ticket_count >= sizeof tickets / sizeof *tickets) abort();
    tickets[ticket_count++] = (clock_ticket){
        .rows=q->count, .jobs=q->job_count, .copies=q->copy_count, .submitted=q->submitted_ns
    };
}

static void clock_claim(lie_row_reader *r, request *q, worker *w, size_t n) {
    if (current_batch || pool_id != r->instance ||
        span_count >= sizeof spans / sizeof *spans) abort();
    current_batch = spans + span_count++;
    *current_batch = (clock_batch){
        .generation=q->generation, .worker=(uint64_t)(w-r->workers), .first=q->next-n, .n=n,
        .claim=monotonic_ns()
    };
}

static ssize_t timed_pread(int fd, void *buffer, size_t size, off_t offset) {
    clock_batch *b = current_batch;
    if (!b) abort();
    uint64_t first = monotonic_ns();
    ssize_t n = pread(fd, buffer, size, offset);
    int saved = errno;
    uint64_t elapsed = monotonic_ns() - first;
    b->reads++;
    if (n > 0) b->bytes += (uint64_t)n;
    b->read_ns += elapsed;
    if (elapsed > b->longest_ns) {
        b->longest_ns = elapsed;
        b->longest_start = first;
    }
    errno = saved;
    return n;
}
