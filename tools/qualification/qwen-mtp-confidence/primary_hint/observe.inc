/* SPDX-License-Identifier: MIT */
/* Test-only. Slots have the same lifetime and unique writer as clock_batch. */
#include <sys/resource.h>

typedef struct {
    uint64_t signature, advised, failed, finished;
    uint64_t input_blocks, voluntary, involuntary, cpu_us;
} service_sample;
static service_sample services[sizeof spans / sizeof *spans];

static void service_begin(lie_row_reader *r, const row_job *jobs, size_t count) {
    service_sample *s = &services[current_batch - spans];
    s->signature = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < count; ++i) {
        s->signature = (s->signature ^ jobs[i].row) * UINT64_C(1099511628211);
        /* The first row is about to be read normally. Never look beyond the
         * claimed microbatch, touch a singleton, or suppress the real read. */
        if (i && r->advise_batch && current_batch->generation == 1) {
            uint64_t pos = r->options.offset + (uint64_t)jobs[i].row * r->info.row_bytes;
            ++s->advised;
            if (posix_fadvise(r->fd, (off_t)pos, (off_t)r->info.row_bytes, POSIX_FADV_WILLNEED))
                ++s->failed;
        }
    }
    s->finished = monotonic_ns();
}

static uint64_t service_us(const struct rusage *u) {
    return ((uint64_t)u->ru_utime.tv_sec + u->ru_stime.tv_sec) * UINT64_C(1000000)
           + u->ru_utime.tv_usec + u->ru_stime.tv_usec;
}

static void service_end(const struct rusage *before) {
    struct rusage after;
    if (getrusage(RUSAGE_THREAD, &after)) abort();
    service_sample *s = &services[current_batch - spans];
    s->input_blocks = after.ru_inblock - before->ru_inblock;
    s->voluntary = after.ru_nvcsw - before->ru_nvcsw;
    s->involuntary = after.ru_nivcsw - before->ru_nivcsw;
    s->cpu_us = service_us(&after) - service_us(before);
}

static void service_report(void) {
    for (size_t i = 0; i < span_count; ++i) {
        const service_sample *s = &services[i];
        fprintf(stderr, "G01_READ_SERVICE [%" PRIu64 ",%" PRIu64 ",%" PRIu64
                ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                ",%" PRIu64 ",%" PRIu64 "]\n", spans[i].generation, spans[i].first,
                s->signature, s->advised, s->failed, s->finished, s->input_blocks,
                s->voluntary, s->involuntary, s->cpu_us);
    }
}
