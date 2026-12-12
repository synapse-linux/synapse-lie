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

typedef struct {
    uint64_t start, finish, copy_begin, copy_end, wait_begin, wait_end;
    lie_row_completion rows;
} interval;

static interval samples[8];
static unsigned count;
static _Thread_local interval *active;
static int (*resume_profiler)(uint64_t), (*pause_profiler)(uint64_t);
static int (*push_range)(const char *), (*pop_range)(void);

static uint64_t stamp(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) abort();
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

lie_row_status __real_lie_row_reader_wait(lie_row_reader *, lie_row_ticket, lie_row_completion *);
lie_row_status __wrap_lie_row_reader_wait(lie_row_reader *r, lie_row_ticket t, lie_row_completion *c) {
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
    return rc;
}

lie_status __real_lie_sequence_prefill(lie_sequence *, const int32_t *, size_t, lie_error *);
lie_status __wrap_lie_sequence_prefill(lie_sequence *s, const int32_t *prefix, size_t n, lie_error *e) {
    if (n != 2048) return __real_lie_sequence_prefill(s, prefix, n, e);
    if (active || count >= 8) abort();
    const bool profile = resume_profiler && count < 3;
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
    for (unsigned i = 0; i < count; ++i) {
        const interval *s = &samples[i];
        fprintf(stderr, "G01_PLE [%u,%" PRIu64 ",%zu,%zu,%" PRIu64 ",%" PRIu64 ",%" PRIu64
                ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "]\n",
                i, s->rows.tag, s->rows.rows, s->rows.elements, s->rows.submitted_ns,
                s->rows.ready_ns, s->start, s->copy_begin, s->wait_begin, s->wait_end,
                s->copy_end, s->finish);
    }
    return rc;
}
