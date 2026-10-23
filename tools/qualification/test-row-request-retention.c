/* SPDX-License-Identifier: MIT */
/* Owned private-file cache/borrow oracles; no model weights or GPU forward. */
#define _GNU_SOURCE 1
#include "lie/row_request_retention.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { WIDTH = 160, ROWS = 8192, COUNT = 1024, CUT = 2560, GUARD = 16 };
static lie_row_retention_hint hint(uint64_t end) {
    return (lie_row_retention_hint){end, 0};
}
static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed = PTHREAD_COND_INITIALIZER;
static bool held, entered;
static atomic_int io_error, interruptions, shortened;
ssize_t __real_pread(int, void *, size_t, off_t);
ssize_t __wrap_pread(int fd, void *out, size_t n, off_t at) {
    pthread_mutex_lock(&mutex);
    if (held) {
        entered = true;
        pthread_cond_broadcast(&changed);
        while (held) pthread_cond_wait(&changed, &mutex);
    }
    pthread_mutex_unlock(&mutex);
    if (atomic_load(&io_error)) { errno = atomic_load(&io_error); return -1; }
    if (atomic_exchange(&interruptions, 0)) { errno = EINTR; return -1; }
    if (atomic_load(&shortened) && n > 7) n = 7;
    return __real_pread(fd, out, n, at);
}
static void hold(bool value) {
    pthread_mutex_lock(&mutex);
    held = value; entered = false;
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&mutex);
}
static void wait_entered(void) {
    pthread_mutex_lock(&mutex);
    while (!entered) pthread_cond_wait(&changed, &mutex);
    pthread_mutex_unlock(&mutex);
}
static uint16_t bits(uint32_t row, unsigned dim) {
    return (uint16_t)(row * 1039u + dim * 73u);
}
static int fixture(void) {
    char path[] = "/tmp/lie-row-retention-XXXXXX";
    int fd = mkstemp(path); assert(fd >= 0 && !unlink(path));
    unsigned char encoded[WIDTH * 2];
    for (uint32_t row = 0; row < ROWS; ++row) {
        for (unsigned d = 0; d < WIDTH; ++d) {
            uint16_t v = bits(row, d);
            encoded[2 * d] = (unsigned char)v;
            encoded[2 * d + 1] = (unsigned char)(v >> 8);
        }
        assert(write(fd, encoded, sizeof(encoded)) == (ssize_t)sizeof(encoded));
    }
    return fd;
}
static lie_row_reader *create(int fd, unsigned readers) {
    lie_row_reader_options o; lie_row_reader_options_init(&o);
    o.descriptor = fd; o.rows = ROWS; o.elements = WIDTH;
    o.readers = readers; o.requests = 3; o.io = LIE_ROW_BUFFERED;
    o.cache_bytes = (size_t)ROWS * WIDTH * 2;
    lie_row_reader *r = NULL;
    assert(lie_row_reader_create(&o, &r) == LIE_ROW_OK);
    return r;
}
static lie_row_reader_info describe(lie_row_reader *r) {
    lie_row_reader_info info; assert(lie_row_reader_describe(r, &info) == LIE_ROW_OK);
    return info;
}
static lie_row_request_retention_info retention(lie_row_reader *r) {
    lie_row_request_retention_info info;
    assert(lie_row_reader_retention_describe(r, &info) == LIE_ROW_OK); return info;
}
static void ids(uint32_t *out, uint32_t begin) {
    for (unsigned k = 0; k < COUNT; ++k) out[k] = begin + COUNT - 1 - k;
}
static void exact(const uint32_t *rows, size_t n, const float *out) {
    for (size_t k = 0; k < n; ++k) for (unsigned d = 0; d < WIDTH; ++d) {
        uint32_t v; memcpy(&v, out + k * WIDTH + d, 4);
        assert(v == (uint32_t)bits(rows[k], d) << 16);
    }
}
static float *storage(void) {
    float *p = malloc(((size_t)COUNT * WIDTH + 2 * GUARD) * sizeof(float));
    assert(p); memset(p, 0x35, ((size_t)COUNT * WIDTH + 2 * GUARD) * sizeof(float));
    return p;
}
static void guards(const float *p) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t k = 0; k < GUARD * sizeof(float); ++k) {
        assert(b[k] == 0x35);
        assert(b[(GUARD + COUNT * WIDTH) * sizeof(float) + k] == 0x35);
    }
}
static void wait_read(lie_row_reader *r, lie_row_ticket t, const uint32_t *rows,
                      float *out, lie_row_status status) {
    lie_row_completion c;
    assert(lie_row_reader_wait(r, t, &c) == LIE_ROW_OK && c.status == status);
    if (status == LIE_ROW_OK) exact(rows, COUNT, out);
    assert(lie_row_reader_collect(r, t, &c) == LIE_ROW_STALE);
}
static void bounded(int fd, uint64_t end, bool ordinary) {
    lie_row_reader *r = create(fd, 1);
    uint32_t input[COUNT]; ids(input, 2048);
    float *s = storage(); lie_row_ticket t;
    lie_row_status rc = ordinary ? lie_row_reader_submit(r, input, COUNT, s + GUARD,
        COUNT * WIDTH, LIE_ROW_DEMAND, 11, &t) : lie_row_reader_submit_retained(r,
        input, COUNT, s + GUARD, COUNT * WIDTH, LIE_ROW_DEMAND, 11, hint(end), &t);
    assert(rc == LIE_ROW_OK); wait_read(r, t, input, s + GUARD, LIE_ROW_OK);
    lie_row_request_retention_info i = retention(r);
    uint64_t bypass = !end || end >= 3072 ? 0 : end <= 2048 ? COUNT : 3072 - end;
    assert(i.bounded_requests == (end != 0));
    assert(i.bypassed_rows == bypass && i.published_rows == COUNT - bypass);
    assert(!describe(r).active && !describe(r).output_bytes);
    guards(s); free(s); assert(lie_row_reader_close(&r, NULL) == LIE_ROW_OK && !r);
}
static void mixed(int fd, bool cancel) {
    lie_row_reader *r = create(fd, 2);
    uint32_t selected[COUNT], native[COUNT]; ids(selected, 2048); ids(native, 4096);
    float *a = storage(), *b = storage(); lie_row_ticket ta, tb;
    hold(true);
    assert(lie_row_reader_submit_retained(r, selected, COUNT, a + GUARD, COUNT * WIDTH,
        LIE_ROW_PREFETCH, 11, hint(CUT), &ta) == LIE_ROW_OK);
    wait_entered();
    assert(lie_row_reader_submit(r, native, COUNT, b + GUARD, COUNT * WIDTH,
        LIE_ROW_DEMAND, 22, &tb) == LIE_ROW_OK);
    lie_row_completion untouched = {.tag = 999}, before = untouched;
    assert(lie_row_reader_collect(r, ta, &untouched) == LIE_ROW_PENDING);
    assert(!memcmp(&untouched, &before, sizeof(before)));
    if (cancel) assert(lie_row_reader_cancel(r, ta) == LIE_ROW_OK);
    hold(false);
    wait_read(r, ta, selected, a + GUARD, cancel ? LIE_ROW_CANCELLED : LIE_ROW_OK);
    wait_read(r, tb, native, b + GUARD, LIE_ROW_OK);
    lie_row_request_retention_info i = retention(r);
    assert(i.bounded_requests == 1 && i.bypassed_rows <= COUNT / 2);
    assert(i.published_rows >= COUNT); /* Untagged high rows never inherit CUT. */
    if (!cancel) assert(i.bypassed_rows == COUNT / 2 && i.published_rows == COUNT + COUNT / 2);
    guards(a); guards(b); free(a); free(b);
    assert(!describe(r).active && !describe(r).output_bytes);
    assert(lie_row_reader_close(&r, NULL) == LIE_ROW_OK);
}
static void cached(int fd) {
    lie_row_reader *r = create(fd, 1);
    uint32_t row = 3071; float one[WIDTH]; lie_row_ticket t;
    assert(lie_row_reader_submit(r, &row, 1, one, WIDTH, LIE_ROW_DEMAND, 1, &t) == LIE_ROW_OK);
    lie_row_completion c; assert(lie_row_reader_wait(r, t, &c) == LIE_ROW_OK && c.status == LIE_ROW_OK);
    uint32_t input[COUNT]; ids(input, 2048); float *s = storage();
    assert(lie_row_reader_submit_retained(r, input, COUNT, s + GUARD, COUNT * WIDTH,
        LIE_ROW_DEMAND, 2, hint(CUT), &t) == LIE_ROW_OK);
    wait_read(r, t, input, s + GUARD, LIE_ROW_OK);
    assert(describe(r).cache_hits == 1 && retention(r).bypassed_rows == COUNT / 2 - 1);
    guards(s); free(s); assert(lie_row_reader_close(&r, NULL) == LIE_ROW_OK);
}
static void invalid(int fd) {
    lie_row_reader *r = create(fd, 1);
    uint32_t input[COUNT]; ids(input, 2048); float *s = storage();
    lie_row_ticket t = {17, 19, 23}, before = t;
    lie_row_reader_info a = describe(r);
    assert(lie_row_reader_retention_limit(NULL, hint(1)) == LIE_ROW_INVALID);
    assert(lie_row_reader_retention_limit(r, hint(ROWS)) == LIE_ROW_OK);
    assert(lie_row_reader_retention_limit(r, hint(UINT64_MAX)) == LIE_ROW_INVALID);
    assert(lie_row_reader_retention_describe(NULL, NULL) == LIE_ROW_INVALID);
    assert(lie_row_reader_retention_describe(r, NULL) == LIE_ROW_INVALID);
    assert(lie_row_reader_submit_retained(r, input, COUNT, s + GUARD, COUNT * WIDTH,
        LIE_ROW_DEMAND, 1, hint(ROWS + 1), &t) == LIE_ROW_INVALID);
    assert(!memcmp(&t, &before, sizeof(t)));
    lie_row_reader_info b = describe(r); assert(!memcmp(&a, &b, sizeof(a)));
    for (size_t k = 0; k < ((size_t)COUNT * WIDTH + 2 * GUARD) * sizeof(float); ++k)
        assert(((unsigned char *)s)[k] == 0x35);
    lie_row_stage_options o; lie_row_stage_options_init(&o); o.reader = r;
    lie_row_stage *p = NULL; assert(lie_row_stage_create(&o, &p) == LIE_ROW_OK);
    lie_row_stage_key key = {1, 2, 3, 4, 0, 64};
    lie_row_stage_info sa, sb; assert(lie_row_stage_describe(p, &sa) == LIE_ROW_OK);
    assert(lie_row_stage_submit_retained(p, &key, input, COUNT, hint(ROWS + 1), &t) == LIE_ROW_INVALID);
    assert(!memcmp(&t, &before, sizeof(t)) && lie_row_stage_describe(p, &sb) == LIE_ROW_OK);
    assert(!memcmp(&sa, &sb, sizeof(sa)));
    assert(lie_row_stage_close(&p) == LIE_ROW_OK);
    free(s); assert(lie_row_reader_close(&r, NULL) == LIE_ROW_OK);
}
static void staged(int fd, bool cancel) {
    lie_row_reader *r = create(fd, 2);
    lie_row_stage_options o; lie_row_stage_options_init(&o); o.reader = r;
    lie_row_stage *p = NULL; assert(lie_row_stage_create(&o, &p) == LIE_ROW_OK);
    uint32_t selected[COUNT], native[COUNT]; ids(selected, 2048); ids(native, 4096);
    lie_row_stage_key ka = {1, 2, 3, 4, 0, 64}, kb = {1, 5, 3, 4, 64, 128};
    lie_row_ticket ta, tb; float *a = storage(), *b = storage();
    hold(true);
    assert(lie_row_stage_submit_retained(p, &ka, selected, COUNT, hint(CUT), &ta) == LIE_ROW_OK);
    wait_entered();
    assert(lie_row_stage_submit(p, &kb, native, COUNT, &tb) == LIE_ROW_OK);
    lie_row_stage_key bad = ka; ++bad.generation;
    assert(lie_row_stage_copy_start(p, ta, &bad, selected, COUNT, a + GUARD,
        COUNT * WIDTH) == LIE_ROW_STALE);
    assert(lie_row_stage_copy_start(p, ta, &ka, selected, COUNT, a + GUARD, COUNT * WIDTH) == LIE_ROW_OK);
    assert(lie_row_stage_copy_start(p, tb, &kb, native, COUNT, b + GUARD, COUNT * WIDTH) == LIE_ROW_OK);
    if (cancel) {
        assert(lie_row_stage_release(p, ta) == LIE_ROW_PENDING);
        /* Release detached the consumer while the stage still owns issued I/O. */
        guards(a); free(a); a = NULL;
    }
    /* The stage owns its copied identity; a caller cannot rewrite issued work. */
    ka.end = 999; memset(selected, 0, sizeof(selected));
    hold(false); lie_row_completion c;
    if (cancel) assert(lie_row_stage_copy_finish(p, ta, false, &c) == LIE_ROW_STALE);
    else {
        assert(lie_row_stage_copy_finish(p, ta, true, &c) == LIE_ROW_OK && c.status == LIE_ROW_OK);
        ids(selected, 2048); exact(selected, COUNT, a + GUARD);
    }
    assert(lie_row_stage_copy_finish(p, tb, true, &c) == LIE_ROW_OK && c.status == LIE_ROW_OK);
    exact(native, COUNT, b + GUARD);
    assert(retention(r).bounded_requests == 1 && retention(r).bypassed_rows <= COUNT / 2);
    assert(retention(r).published_rows >= COUNT);
    if (!cancel) { assert(retention(r).bypassed_rows == COUNT / 2); guards(a); }
    guards(b); free(a); free(b);
    lie_row_stage_info info;
    assert(lie_row_stage_describe(p, &info) == LIE_ROW_OK && (!info.active || cancel));
    assert(lie_row_stage_close(&p) == LIE_ROW_OK && !p);
    assert(lie_row_reader_close(&r, NULL) == LIE_ROW_OK);
}
static void interrupted(int fd, bool failure) {
    lie_row_reader *r = create(fd, 1); uint32_t input[COUNT]; ids(input, 2048);
    float *s = storage(); lie_row_ticket t;
    if (failure) atomic_store(&io_error, EIO);
    else { atomic_store(&interruptions, 1); atomic_store(&shortened, 1); }
    assert(lie_row_reader_submit_retained(r, input, COUNT, s + GUARD, COUNT * WIDTH,
        LIE_ROW_DEMAND, 1, hint(CUT), &t) == LIE_ROW_OK);
    wait_read(r, t, input, s + GUARD, failure ? LIE_ROW_IO : LIE_ROW_OK);
    assert(describe(r).read_calls >= COUNT);
    assert(describe(r).io_failures == (uint64_t)failure);
    if (failure) assert(!retention(r).published_rows && !retention(r).bypassed_rows);
    guards(s); free(s); atomic_store(&io_error, 0); atomic_store(&shortened, 0);
    assert(lie_row_reader_close(&r, NULL) == LIE_ROW_OK);
}
static void minimum(int fd) {
    for (unsigned k = 0; k < 3; ++k) {
        lie_row_reader *r = create(fd, 1); uint32_t input[COUNT]; ids(input, 2048);
        if (k == 2) for (size_t i = 0; i < COUNT; ++i) input[i] = 4096 + (uint32_t)(i % 32);
        lie_row_retention_hint h = {CUT, k ? COUNT : COUNT + 1};
        float *s = storage(); lie_row_ticket t;
        assert(lie_row_reader_submit_retained(r, input, COUNT, s + GUARD, COUNT * WIDTH,
            LIE_ROW_DEMAND, 1, h, &t) == LIE_ROW_OK);
        wait_read(r, t, input, s + GUARD, LIE_ROW_OK);
        assert(retention(r).bounded_requests == (uint64_t)(k == 1));
        assert(retention(r).bypassed_rows == (uint64_t)(k == 1 ? COUNT / 2 : 0));
        lie_row_retention_geometry g;
        assert(lie_row_reader_retention_geometry(r, &g) == LIE_ROW_OK);
        assert(g.rows == ROWS && g.elements == WIDTH && g.encoding == LIE_WEIGHT_ENCODING_BF16 &&
            g.submitted == 1 && g.configured_readers == 1 && g.cache_slots == ROWS);
        h.minimum_unique_rows = SIZE_MAX;
        assert(lie_row_reader_retention_limit(r, h) == LIE_ROW_INVALID);
        assert(lie_row_reader_retention_geometry(r, NULL) == LIE_ROW_INVALID);
        guards(s); free(s); assert(lie_row_reader_close(&r, NULL) == LIE_ROW_OK);
    }
}
int main(int argc, char **argv) {
    assert(argc == 2); int fd = fixture();
    if (!strcmp(argv[1], "native")) bounded(fd, 0, true);
    else if (!strcmp(argv[1], "bounded")) bounded(fd, CUT, false);
    else if (!strcmp(argv[1], "limits")) { bounded(fd, 1, false); bounded(fd, ROWS, false); invalid(fd); }
    else if (!strcmp(argv[1], "mixed")) mixed(fd, false);
    else if (!strcmp(argv[1], "cancel")) mixed(fd, true);
    else if (!strcmp(argv[1], "cached")) cached(fd);
    else if (!strcmp(argv[1], "stage")) staged(fd, false);
    else if (!strcmp(argv[1], "stage-cancel")) staged(fd, true);
    else if (!strcmp(argv[1], "interrupted")) interrupted(fd, false);
    else if (!strcmp(argv[1], "io-error")) interrupted(fd, true);
    else if (!strcmp(argv[1], "minimum")) minimum(fd);
    else assert(!"unknown private retention case");
    assert(!close(fd)); puts("private request-retention fixture passed"); return 0;
}
