/* SPDX-License-Identifier: MIT */
/* Private Linux diagnostic. Only inspect the small, harvested job list.
 * One record per issued row, owned by a single worker until pool retirement. */
#include <sys/mman.h>
#include <sys/resource.h>

enum { PAGE_JOBS = 48, PAGE_TICKETS = 129 };
typedef struct {
    uint64_t offset, start, elapsed, enter, leave, cpu, blocks, voluntary, involuntary;
    unsigned submitted, before, after;
} page_sample;
typedef struct {
    uint64_t begin, end;
    page_sample samples[PAGE_JOBS];
} page_ticket;
static page_ticket page_log[PAGE_TICKETS];
static unsigned char *view;
static uint64_t origin;
static size_t extent;
static _Thread_local struct rusage counters;
static _Thread_local uint64_t thread_start;

static uint64_t thread_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts)) abort();
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static unsigned pages_mask(uint64_t offset) {
    uint64_t start = (offset - origin) / PAGE * PAGE;
    unsigned char v[2] = {0, 0};
    if (offset < origin || offset - origin > extent - 320 ||
        mincore(view + start, offset - origin - start + 320, v)) abort();
    return (v[0] & 1u) | ((v[1] & 1u) << 1);
}

static void pages_submit(lie_row_reader *r, request *q) {
    if (q->generation == 1) {
        struct stat st;
        const uint64_t size = r->options.rows * UINT64_C(320);
        if (view || r->info.direct || r->info.row_bytes != 320 || !r->options.rows ||
            r->options.rows > UINT32_MAX || q->count != 32768 || sysconf(_SC_PAGESIZE) != PAGE ||
            fstat(r->fd, &st) || st.st_uid != geteuid() || !S_ISREG(st.st_mode) ||
            st.st_size < 0 || size > (uint64_t)st.st_size ||
            r->options.offset > (uint64_t)st.st_size-size) abort();
        origin = r->options.offset / PAGE * PAGE;
        extent = (size_t)(size + r->options.offset - origin);
        view = mmap(NULL, extent, PROT_NONE, MAP_PRIVATE, r->fd, (off_t)origin);
        if (view == MAP_FAILED || !view) abort();
        fprintf(stderr, "G01_VIEW [%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "]\n",
                (uint64_t)st.st_dev, (uint64_t)st.st_ino, r->options.offset, size);
        return;
    }
    if (!view || q->generation > PAGE_TICKETS || q->count > PAGE_JOBS) abort();
    page_ticket *t = &page_log[q->generation-1];
    t->begin = monotonic_ns();
    for (size_t i = 0; i < q->job_count; ++i) {
        page_sample *s = &t->samples[i];
        s->offset = r->options.offset + (uint64_t)q->jobs[i].row * 320;
        s->submitted = pages_mask(s->offset);
    }
    t->end = monotonic_ns();
}

static page_sample *pages_before(const clock_batch *b, size_t size, off_t offset) {
    if (b->generation == 1) return NULL;
    if (b->n != 1 || b->first >= PAGE_JOBS || b->reads || size != 320) abort();
    page_sample *s = &page_log[b->generation-1].samples[b->first];
    if (s->offset != (uint64_t)offset || s->enter) abort();
    s->enter = monotonic_ns();
    s->before = pages_mask(s->offset);
    if (getrusage(RUSAGE_THREAD, &counters)) abort();
    thread_start = thread_ns();
    return s;
}

static void pages_after(page_sample *s, uint64_t start, uint64_t elapsed, ssize_t bytes) {
    struct rusage end;
    s->cpu = thread_ns() - thread_start;
    if (bytes != 320 || getrusage(RUSAGE_THREAD, &end)) abort();
    s->after = pages_mask(s->offset);
    s->leave = monotonic_ns();
    s->start = start;
    s->elapsed = elapsed;
    s->blocks = (uint64_t)(end.ru_inblock - counters.ru_inblock);
    s->voluntary = (uint64_t)(end.ru_nvcsw - counters.ru_nvcsw);
    s->involuntary = (uint64_t)(end.ru_nivcsw - counters.ru_nivcsw);
}

static void pages_retire(const lie_row_reader *r) {
    if (r->instance != pool_id || !view) return;
    if (munmap(view, extent)) abort();
    view = NULL;
    for (size_t k = 1; k < ticket_count; ++k) {
        const page_ticket *t = page_log + k;
        fprintf(stderr, "G01_VIEW_TIME [%zu,%" PRIu64 ",%" PRIu64 "]\n",
                k+1, t->begin, t->end);
        for (size_t i = 0; i < tickets[k].jobs; ++i) {
            const page_sample *s = &t->samples[i];
            fprintf(stderr, "G01_READ [%zu,%zu,%" PRIu64 ",%u,%u,%u,%" PRIu64 ",%" PRIu64
                    ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "]\n",
                    k+1, i, s->offset, s->submitted, s->before, s->after, s->enter,
                    s->start, s->elapsed, s->leave, s->cpu, s->blocks, s->voluntary, s->involuntary);
        }
    }
}
