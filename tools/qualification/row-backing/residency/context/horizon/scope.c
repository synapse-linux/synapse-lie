// SPDX-License-Identifier: MIT
// Link-only clock and prompt hint for the synchronous C1 checkpoint probe.
#define _POSIX_C_SOURCE 200809L
#include "worker_internal.h"
#include "hint.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// No pointers cross the link observer. The real owner copies the number
// once at construction. It never consults this scope at execution time.
static _Thread_local size_t entering;

size_t g01_acquiring_rows(void) { return entering; }

static uint64_t stamp(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) return 0;
    return (uint64_t)t.tv_sec*1000000000 + (uint64_t)t.tv_nsec;
}

lie_status __real_lie_core_resident_acquire(lie_core *, lie_job *, lie_sequence **, lie_error *);
lie_status __wrap_lie_core_resident_acquire(lie_core *w, lie_job *j, lie_sequence **s, lie_error *e) {
    if (entering || !j || !j->explicit_checkpoint || j->tokens != j->request.token_count ||
        !s || *s || !(entering = initial_rows(j->tokens, j->output_limit))) return LIE_INVALID;
    const char *selected = getenv("LIE_DIAG_Q4_INITIAL_HINT");
    if (!selected || strcmp(selected, "1") != 0) entering = G01_FIRST_ROWS;
    const uint64_t a = stamp();
    lie_status rc = __real_lie_core_resident_acquire(w, j, s, e);
    const uint64_t b = stamp();
    size_t rows = entering;
    entering = 0;
    fprintf(stderr, "G01_ACQUIRE [%zu,%u,%zu,%llu,%llu,%d]\n", (size_t)j->tokens,
            (unsigned)j->output_limit, rows, (unsigned long long)a, (unsigned long long)b, (int)rc);
    return rc;
}

lie_status __real_lie_sequence_close(lie_sequence **, lie_error *);
lie_status __wrap_lie_sequence_close(lie_sequence **s, lie_error *e) {
    const bool active = s && *s;
    const uint64_t a = stamp();
    lie_status rc = __real_lie_sequence_close(s, e);
    const uint64_t b = stamp();
    if (active) fprintf(stderr, "G01_CLOSE [%llu,%llu,%d,%u]\n",
        (unsigned long long)a, (unsigned long long)b, (int)rc, (unsigned)(*s != NULL));
    return rc;
}
