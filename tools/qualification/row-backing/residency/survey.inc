/* SPDX-License-Identifier: MIT */
/* Test-only. Sample the sorted jobs in the original file before workers
 * see this ticket. Readiness remains on the existing reader clock. */
typedef struct {
    uint64_t start, finish, pages, missing, signature, blocks, batches;
} prompt_survey;
static prompt_survey surveys[PAGE_TICKETS];

static void survey_submit(lie_row_reader *r, request *q) {
    if (q->count != 32768) return;
    if (r->pp.view || !view || r->options.offset != origin || !q->job_count)
        abort();
    prompt_survey *s = surveys + q->generation-1;
    s->signature = UINT64_C(14695981039346656037);
    uint64_t last = UINT64_MAX;
    s->start = monotonic_ns();
    for (size_t i = 0; i < q->job_count; ++i) {
        uint64_t row = q->jobs[i].row;
        if (row >= r->options.rows || (i && row <= q->jobs[i-1].row)) abort();
        for (uint64_t page = row*320/PAGE; page <= (row*320+319)/PAGE; ++page) {
            if (page == last) continue;
            unsigned char bit;
            if (mincore(view + page*PAGE, 1, &bit)) abort();
            s->pages++;
            s->missing += !(bit & 1u);
            s->signature = (s->signature ^ page)*UINT64_C(1099511628211);
            last = page;
        }
    }
    s->finish = monotonic_ns();
}

static long worker_blocks(void) {
    struct rusage u;
    if (getrusage(RUSAGE_THREAD, &u) || u.ru_inblock < 0) abort();
    return u.ru_inblock;
}

static void survey_retire(void) {
    for (size_t i = 0; i < ticket_count; ++i) {
        const prompt_survey *s = surveys+i;
        if (!s->start) continue;
        fprintf(stderr, "G01_PREFILL_PAGES [%zu,%" PRIu64 ",%" PRIu64 ",%" PRIu64
                ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "]\n",
                i+1, s->start, s->finish, s->pages, s->missing, s->signature,
                s->blocks, s->batches);
    }
}
