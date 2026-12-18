/* SPDX-License-Identifier: MIT */
/* Link-only C8 prompt observer. One reader, eight distinct sequence tags.
 * mincore observes the file mapping before the pool sees any of these jobs.
 * The worker reports actual cache decisions under the existing pool lock. */
#include <inttypes.h>
#include <sys/mman.h>
#include <sys/resource.h>

enum { PAGE_TICKETS = 8, GATHER_ROWS = 32768 };
static unsigned char *view;
static size_t extent;
static uint64_t origin, pool_id;
typedef struct {
    uint64_t calls, bytes, hits, row_signature;
    size_t jobs, issued;
    unsigned char cached[GATHER_ROWS/4], missing[2*GATHER_ROWS/4];
} c8_reader_sample;
static c8_reader_sample observations[PAGE_TICKETS];

/* Insert the existing sorted-page survey. */

static void c8_submit(lie_row_reader *r, request *q) {
    if (q->count != GATHER_ROWS) return;
    if (r->info.direct || r->info.row_bytes != 320 || !q->tag || q->tag > PAGE_TICKETS ||
        q->copy_count + q->job_count != q->count || r->options.offset % PAGE) abort();
    if (!view) {
        struct stat st;
        if (sysconf(_SC_PAGESIZE) != PAGE || fstat(r->fd, &st) || st.st_uid != geteuid() ||
            !S_ISREG(st.st_mode) || st.st_size < 0 || r->options.rows > SIZE_MAX/320) abort();
        extent = r->options.rows * 320;
        origin = r->options.offset;
        if (extent > (uint64_t)st.st_size || origin > (uint64_t)st.st_size-extent) abort();
        pool_id = r->instance;
        view = mmap(NULL, extent, PROT_NONE, MAP_PRIVATE, r->fd, (off_t)origin);
        if (view == MAP_FAILED || !view) abort();
    }
    c8_reader_sample *m = observations + q->tag-1;
    if (pool_id != r->instance || m->jobs) abort();
    m->jobs = q->job_count;
    m->row_signature = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < m->jobs; ++i)
        m->row_signature = (m->row_signature ^ q->jobs[i].row)*UINT64_C(1099511628211);
    survey_submit(r, q);
}

static void c8_batch(const request *q, size_t first, size_t n, unsigned hits,
                     read_counts counts, long before, long after) {
    c8_reader_sample *m = observations + q->tag-1;
    prompt_survey *s = surveys + q->tag-1;
    if (before < 0 || after < before || first+n > m->jobs || n > READ_BATCH) abort();
    for (size_t j = 0; j < n; ++j) {
        size_t k = first+j;
        if ((hits >> j) & 1u)
            m->cached[k/4] |= 1u << (k%4);
    }
    m->issued += n;
    m->hits += counts.hits;
    m->calls += counts.calls;
    m->bytes += counts.bytes;
    s->blocks += (uint64_t)(after-before);
    ++s->batches;
}

static void c8_bits(const unsigned char *data, size_t bits) {
    for (size_t i = 0; i < (bits+3)/4; ++i)
        fputc("0123456789abcdef"[data[i]], stderr);
}

static void c8_retire(lie_row_reader *r) {
    if (!view || r->instance != pool_id) return;
    if (munmap(view, extent)) abort();
    view = NULL;
    survey_retire();
    for (size_t i = 0; i < PAGE_TICKETS; ++i) {
        const c8_reader_sample *m = observations+i;
        if (!m->jobs) continue;
        fprintf(stderr, "G01_C8_READ [%zu,%zu,%zu,%" PRIu64 ",%" PRIu64 ",%" PRIu64
                ",%" PRIu64 ",\"", i+1, m->jobs, m->issued, m->hits, m->calls, m->bytes,
                m->row_signature);
        c8_bits(m->cached, m->jobs);
        fputs("\",\"", stderr);
        c8_bits(m->missing, surveys[i].pages);
        fputs("\"]\n", stderr);
    }
}
