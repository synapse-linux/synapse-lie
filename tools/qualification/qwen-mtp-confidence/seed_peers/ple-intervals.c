/* SPDX-License-Identifier: MIT */
/* Link-only probe for a single C8 cohort. The owner executes each 2K
 * prefill synchronously. Print after join, outside the measured interval. */
#define _POSIX_C_SOURCE 200809L
#include "lie/executor.h"
#include "lie/row_stage.h"
#include <dlfcn.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef G01_PLE_IO
#include "lie/qwen_preparation.h"
typedef struct {
    uint64_t rchar, syscr, read_bytes;
} io_sample;

/* Process-wide counters. Pair by submission order on the single owner.
 * Logical reads include the observer and any runtime or profiler threads. */
static io_sample sample_io(void) {
    io_sample out = {0};
    FILE *f = fopen("/proc/self/io", "r");
    if (!f) abort();
    char key[64];
    uint64_t value;
    unsigned fields = 0;
    while (fscanf(f, "%63s %" SCNu64, key, &value) == 2) {
        if (!strcmp(key, "rchar:")) { out.rchar = value; fields |= 1; }
        if (!strcmp(key, "syscr:")) { out.syscr = value; fields |= 2; }
        if (!strcmp(key, "read_bytes:")) { out.read_bytes = value; fields |= 4; }
    }
    if (ferror(f) || fclose(f) || fields != 7) abort();
    return out;
}
#endif

typedef struct {
    uint64_t start, finish, copy_begin, copy_end, wait_begin, wait_end;
    lie_row_completion rows;
#ifdef G01_PLE_IO
    io_sample before, after;
    uint64_t sequence;
#endif
} interval;

static interval samples[8];
static unsigned count;
static _Thread_local interval *active;
static int (*resume_profiler)(uint64_t), (*pause_profiler)(uint64_t);
static int (*push_range)(const char *), (*pop_range)(void);

#ifdef G01_PLE_IO
lie_status __real_lie_qwen_preparation_submit(lie_qwen_preparation *,
    const lie_qwen_preparation_sequence *, uint32_t, const int32_t *, size_t,
    const int32_t *, size_t, uint64_t *, lie_error *);
lie_status __wrap_lie_qwen_preparation_submit(lie_qwen_preparation *p,
    const lie_qwen_preparation_sequence *s, uint32_t begin, const int32_t *history,
    size_t length, const int32_t *tokens, size_t n, uint64_t *ticket, lie_error *error) {
    if (active || count >= 8 || begin || n != 2048 || samples[count].sequence) abort();
    samples[count].sequence = s->sequence;
    samples[count].before = sample_io();
    return __real_lie_qwen_preparation_submit(p, s, begin, history, length, tokens, n, ticket, error);
}
#endif

static uint64_t stamp(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) abort();
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

lie_row_status __real_lie_row_reader_wait(lie_row_reader *, lie_row_ticket, lie_row_completion *);
#ifdef G01_DECODE_WAITS
uint64_t g01_reader_begin(void);
void g01_reader_end(uint64_t);
void g01_decode_report(void);
#endif
lie_row_status __wrap_lie_row_reader_wait(lie_row_reader *r, lie_row_ticket t, lie_row_completion *c) {
#ifdef G01_DECODE_WAITS
    if (!active) {
        uint64_t start = g01_reader_begin();
        lie_row_status rc = __real_lie_row_reader_wait(r, t, c);
        g01_reader_end(start);
        return rc;
    }
#endif
    if (!active || !active->copy_begin || active->copy_end)
        return __real_lie_row_reader_wait(r, t, c);
    if (active->wait_begin) abort();
    active->wait_begin = stamp();
    lie_row_status rc = __real_lie_row_reader_wait(r, t, c);
    active->wait_end = stamp();
    return rc;
}

lie_row_status __real_lie_row_stage_copy_finish(lie_row_stage *, lie_row_ticket, bool, lie_row_completion *);
lie_row_status __wrap_lie_row_stage_copy_finish(lie_row_stage *p, lie_row_ticket t, bool wait,
                                                lie_row_completion *c) {
    if (!active) return __real_lie_row_stage_copy_finish(p, t, wait, c);
    if (active->copy_begin || !wait) abort();
    active->copy_begin = stamp();
    lie_row_status rc = __real_lie_row_stage_copy_finish(p, t, wait, c);
    active->copy_end = stamp();
    if (rc == LIE_ROW_OK) active->rows = *c;
#ifdef G01_PLE_IO
    active->after = sample_io();
#endif
    return rc;
}

lie_status __real_lie_sequence_prefill(lie_sequence *, const int32_t *, size_t, lie_error *);
lie_status __wrap_lie_sequence_prefill(lie_sequence *s, const int32_t *prefix, size_t n, lie_error *e) {
    if (n != 2048) return __real_lie_sequence_prefill(s, prefix, n, e);
    if (active || count >= 8) abort();
#ifdef G01_PLE_IO
    const bool profile = resume_profiler != NULL;
#else
    const bool profile = resume_profiler && count < 3;
#endif
    active = &samples[count++];
    if (profile && (resume_profiler(0) || push_range("lie.c8.prefill") < 0)) abort();
    active->start = stamp();
    lie_status rc = __real_lie_sequence_prefill(s, prefix, n, e);
    active->finish = stamp();
    if (profile && (pop_range() < 0 || pause_profiler(0))) abort();
    active = NULL;
    return rc;
}

int __real_main(int, char **);
static bool bind_function(void *lib, const char *name, void *target, size_t size) {
    void *symbol = dlsym(lib, name);
    if (!symbol || sizeof symbol != size) return false;
    memcpy(target, &symbol, size);
    return true;
}

int __wrap_main(int argc, char **argv) {
    const char *path = getenv("LIE_DIAG_C8_ROCTX");
    if (path) {
        void *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!lib) return 1;
        if (!bind_function(lib, "roctxProfilerResume", &resume_profiler, sizeof resume_profiler) ||
            !bind_function(lib, "roctxProfilerPause", &pause_profiler, sizeof pause_profiler) ||
            !bind_function(lib, "roctxRangePushA", &push_range, sizeof push_range) ||
            !bind_function(lib, "roctxRangePop", &pop_range, sizeof pop_range)) return 1;
    }
    int rc = __real_main(argc, argv);
#ifdef G01_DECODE_WAITS
    g01_decode_report();
#endif
    for (unsigned i = 0; i < count; ++i) {
        const interval *s = &samples[i];
        fprintf(stderr, "G01_PLE [%u,%" PRIu64 ",%zu,%zu,%" PRIu64 ",%" PRIu64 ",%" PRIu64
                ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "]\n",
                i, s->rows.tag, s->rows.rows, s->rows.elements, s->rows.submitted_ns,
                s->rows.ready_ns, s->start, s->copy_begin, s->wait_begin, s->wait_end,
                s->copy_end, s->finish);
#ifdef G01_PLE_IO
        fprintf(stderr, "G01_IO [%u,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "]\n",
                i, s->sequence, s->before.rchar, s->before.syscr, s->before.read_bytes,
                s->after.rchar, s->after.syscr, s->after.read_bytes);
#endif
    }
    return rc;
}
