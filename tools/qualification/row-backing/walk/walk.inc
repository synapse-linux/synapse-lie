/* SPDX-License-Identifier: MIT */
/* One private C1 pool, four 2K increments and at most 4 x 128 decode calls.
 * Worker claims have exclusive indices. Only the original collection thread
 * records direct wait boundaries. Publish once, after all workers join. */
typedef struct {
    uint64_t rows, jobs, copies, submitted, ready, collected, wait_start, wait_end;
    uint64_t calls, primary, alternate;
} walk_ticket;
typedef struct { uint64_t generation, first, n, reads; } clock_batch;
static _Thread_local clock_batch claim;
static walk_ticket tickets[516];
static size_t ticket_count;
static uint64_t pool_id;

/* Insert private page sampler. */

static void walk_submit(lie_row_reader *r, request *q) {
    if (!ticket_count) pool_id = r->instance;
    if (r->instance != pool_id || q->generation != ticket_count+1 ||
        ticket_count >= PAGE_TICKETS || q->job_count > q->count) abort();
    tickets[ticket_count++] = (walk_ticket){
        .rows=q->count, .jobs=q->job_count, .copies=q->copy_count, .submitted=q->submitted_ns
    };
    pages_submit(r, q);
}

static ssize_t walk_read(int fd, void *target, size_t size, off_t offset) {
    page_sample *s = pages_before(&claim, size, offset);
    if (!s) return pread(fd, target, size, offset);
    uint64_t start = monotonic_ns();
    ssize_t n = pread(fd, target, size, offset);
    int saved = errno;
    pages_after(s, start, monotonic_ns()-start, n);
    claim.reads++;
    errno = saved;
    return n;
}

static void walk_retire(lie_row_reader *r) {
    if (r->instance != pool_id || !ticket_count) return;
    pages_retire(r);
    for (size_t i = 0; i < ticket_count; ++i) {
        const walk_ticket *t = tickets+i;
        fprintf(stderr, "G01_WALK [%zu,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                ",%" PRIu64 ",%" PRIu64 "]\n", i+1, t->rows, t->jobs, t->copies, t->submitted,
                t->ready, t->collected, t->wait_start, t->wait_end, t->calls, t->primary, t->alternate);
    }
}
