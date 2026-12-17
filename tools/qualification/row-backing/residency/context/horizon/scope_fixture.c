// SPDX-License-Identifier: MIT
#define _POSIX_C_SOURCE 200809L
#include "worker_internal.h"
#include "hint.h"
#include <assert.h>
#include <stdlib.h>

lie_status __wrap_lie_core_resident_acquire(lie_core *, lie_job *, lie_sequence **, lie_error *);
lie_status __wrap_lie_sequence_close(lie_sequence **, lie_error *);

static pthread_barrier_t overlap;

lie_status __real_lie_core_resident_acquire(lie_core *w, lie_job *j, lie_sequence **s, lie_error *e) {
    size_t expected = j->tokens == 2048 ? 16384 : 32768;
    assert(g01_acquiring_rows() == expected);
    assert(__wrap_lie_core_resident_acquire(w, j, s, e) == LIE_INVALID);
    int rc = pthread_barrier_wait(&overlap);
    assert(!rc || rc == PTHREAD_BARRIER_SERIAL_THREAD);
    assert(g01_acquiring_rows() == expected);
    if (expected == 16384) return LIE_BACKEND_FAILED;
    *s = (lie_sequence *)(void *)j;
    return LIE_OK;
}

lie_status __real_lie_sequence_close(lie_sequence **s, lie_error *e) {
    (void)e;
    assert(!g01_acquiring_rows() && *s);
    *s = NULL;
    return LIE_OK;
}

static void *run(void *arg) {
    lie_sequence *s = NULL;
    lie_job j = {0};
    j.tokens = j.request.token_count = *(const unsigned *)arg;
    j.output_limit = 128;
    assert(__wrap_lie_core_resident_acquire(NULL, &j, &s, NULL) == LIE_INVALID);
    j.explicit_checkpoint = true;
    lie_status rc = __wrap_lie_core_resident_acquire(NULL, &j, &s, NULL);
    assert(!g01_acquiring_rows());
    if (j.tokens == 2048) assert(rc == LIE_BACKEND_FAILED && !s);
    else assert(rc == LIE_OK && s && __wrap_lie_sequence_close(&s, NULL) == LIE_OK && !s);
    return NULL;
}

int main(void) {
    assert(!setenv("LIE_DIAG_Q4_INITIAL_HINT", "1", 1));
    assert(!initial_rows(0, 1) && !initial_rows(1, 0) && !initial_rows(SIZE_MAX, 8));
    assert(!initial_rows(1, SIZE_MAX) && !initial_rows(G01_CAPACITY, 1));
    assert(initial_rows(G01_LIMIT-136,128) == 16384);
    assert(initial_rows(G01_LIMIT-135,128) == 32768);
    assert(initial_rows(G01_CAPACITY-128,128) == 32768);
    assert(!initial_rows(G01_CAPACITY-127,128));
    for (unsigned i = 1; i <= 10; ++i)
        assert(initial_rows(i*2048,128) == (i <= 5 ? 16384 : 32768));
    pthread_t a, b;
    unsigned short_job = 2048, long_job = 20480;
    assert(!pthread_barrier_init(&overlap, NULL, 2));
    assert(!pthread_create(&a, NULL, run, &short_job));
    assert(!pthread_create(&b, NULL, run, &long_job));
    assert(!pthread_join(a, NULL) && !pthread_join(b, NULL));
    assert(!pthread_barrier_destroy(&overlap));
    return 0;
}
