/* SPDX-License-Identifier: MIT */
/* Private synthetic files only: no model, GPU or performance qualification. */
#define _GNU_SOURCE
#include "lie/row_reader.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { WIDTH = 160, ROWS = 4096, SLOTS = 1024, GUARD = 16, COUNT = 2 * SLOTS + 4 };
static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed = PTHREAD_COND_INITIALIZER;
static bool held, entered;
static atomic_int io_fault, interrupts, short_read;
ssize_t __real_pread(int, void *, size_t, off_t);
ssize_t __wrap_pread(int fd, void *out, size_t n, off_t at) {
    pthread_mutex_lock(&mutex);
    if (held) {
        entered = true;
        pthread_cond_broadcast(&changed);
        while (held)
            pthread_cond_wait(&changed, &mutex);
    }
    pthread_mutex_unlock(&mutex);
    if (atomic_load(&io_fault)) { errno = EIO; return -1; }
    if (atomic_load(&interrupts) > 0) {
        atomic_fetch_sub(&interrupts, 1); errno = EINTR; return -1;
    }
    if (atomic_load(&short_read) && n > 7) n = 7;
    return __real_pread(fd, out, n, at);
}
static void hold(void) {
    pthread_mutex_lock(&mutex); held = true; entered = false;
    pthread_mutex_unlock(&mutex);
}
static void reached(void) {
    struct timespec until;
    assert(!clock_gettime(CLOCK_REALTIME, &until)); until.tv_sec += 5;
    pthread_mutex_lock(&mutex);
    while (!entered) assert(!pthread_cond_timedwait(&changed, &mutex, &until));
    pthread_mutex_unlock(&mutex);
}
static void release(void) {
    pthread_mutex_lock(&mutex); held = false;
    pthread_cond_broadcast(&changed); pthread_mutex_unlock(&mutex);
}
static uint16_t bits(uint32_t row, uint32_t dim) {
    /* Include every exponent/sign and distinguish colliding cache keys. */
    return (uint16_t)(row * 1039u + dim * 73u);
}
static int private_file(unsigned width) {
    char path[] = "/tmp/lie-row-cache-first-XXXXXX";
    int fd = mkstemp(path); assert(fd >= 0 && !unlink(path));
    unsigned char encoded[WIDTH * 2];
    for (uint32_t row = 0; row < ROWS; ++row) {
        for (unsigned dim = 0; dim < width; ++dim) {
            uint16_t x = bits(row, dim);
            encoded[dim * 2] = (unsigned char)x;
            encoded[dim * 2 + 1] = (unsigned char)(x >> 8);
        }
        assert(write(fd, encoded, width * 2) == (ssize_t)(width * 2));
    }
    return fd;
}
static lie_row_reader *create(int fd, unsigned width, const char *mode, unsigned workers) {
    if (mode) assert(!setenv("LIE_DIAG_ROW_CACHE_FIRST", mode, 1));
    else assert(!unsetenv("LIE_DIAG_ROW_CACHE_FIRST"));
    lie_row_reader_options o; lie_row_reader_options_init(&o);
    o.descriptor = fd; o.rows = ROWS; o.elements = width; o.readers = workers;
    o.cache_bytes = (size_t)SLOTS * width * 2; o.io = LIE_ROW_BUFFERED;
    lie_row_reader *r = NULL; assert(lie_row_reader_create(&o, &r) == LIE_ROW_OK);
    return r;
}
static lie_row_completion wait_for(lie_row_reader *r, lie_row_ticket t) {
    lie_row_completion c;
    assert(lie_row_reader_wait(r, t, &c) == LIE_ROW_OK);
    assert(c.submitted_ns && c.ready_ns >= c.submitted_ns);
    return c;
}
static void exact(const uint32_t *ids, size_t n, unsigned width, const float *out) {
    for (size_t i = 0; i < n; ++i)
        for (unsigned dim = 0; dim < width; ++dim) {
            uint32_t actual; memcpy(&actual, out + i * width + dim, sizeof(actual));
            assert(actual == (uint32_t)bits(ids[i], dim) << 16);
        }
}
static lie_row_reader_info describe(lie_row_reader *r) {
    lie_row_reader_info info;
    assert(lie_row_reader_describe(r, &info) == LIE_ROW_OK); return info;
}
static void seed(lie_row_reader *r, unsigned width) {
    uint32_t ids[SLOTS];
    float *out = malloc((size_t)SLOTS * width * sizeof(*out)); assert(out);
    for (unsigned i = 0; i < SLOTS; ++i) ids[i] = i + 2 * SLOTS;
    lie_row_ticket t;
    assert(lie_row_reader_submit(r, ids, SLOTS, out, (size_t)SLOTS * width,
                                LIE_ROW_DEMAND, 1, &t) == LIE_ROW_OK);
    assert(wait_for(r, t).status == LIE_ROW_OK); exact(ids, SLOTS, width, out); free(out);
}
static void guard(const float *storage, unsigned width) {
    const unsigned char *p = (const unsigned char *)storage;
    for (size_t i = 0; i < GUARD * sizeof(float); ++i) {
        assert(p[i] == 0x35);
        assert(p[(GUARD + (size_t)COUNT * width) * sizeof(float) + i] == 0x35);
    }
}
static void collision(int fd, unsigned width, const char *mode, bool first, unsigned workers) {
    lie_row_reader *r = create(fd, width, mode, workers); seed(r, width);
    /* Changes after create do not affect a live reader. */
    assert(!setenv("LIE_DIAG_ROW_CACHE_FIRST", first ? "0" : "1", 1));
    uint32_t ids[COUNT];
    for (unsigned i = 0; i < SLOTS; ++i) {
        ids[2 * i] = 3 * SLOTS - 1 - i; ids[2 * i + 1] = SLOTS - 1 - i;
    }
    ids[2 * SLOTS] = ids[0]; ids[2 * SLOTS + 1] = ids[1];
    ids[2 * SLOTS + 2] = ids[COUNT - 5]; ids[2 * SLOTS + 3] = ids[COUNT - 6];
    size_t bytes = (2 * GUARD + (size_t)COUNT * width) * sizeof(float);
    float *storage = malloc(bytes); assert(storage); memset(storage, 0x35, bytes);
    float *out = storage + GUARD;
    lie_row_reader_info before = describe(r); lie_row_ticket t;
    assert(lie_row_reader_submit(r, ids, COUNT, out, (size_t)COUNT * width,
                                LIE_ROW_DEMAND, 9, &t) == LIE_ROW_OK);
    lie_row_completion c = wait_for(r, t);
    assert(c.status == LIE_ROW_OK && c.rows == COUNT && c.elements == (size_t)COUNT * width);
    exact(ids, COUNT, width, out); guard(storage, width);
    lie_row_reader_info after = describe(r);
    assert(after.read_calls - before.read_calls == (first ? SLOTS : 2 * SLOTS));
    assert(after.cache_hits - before.cache_hits == (first ? SLOTS : 0));
    assert(after.unique_rows - before.unique_rows == 2 * SLOTS);
    assert(after.owned_bytes == before.owned_bytes && !after.active && !after.output_bytes);
    assert(lie_row_reader_collect(r, t, &c) == LIE_ROW_STALE);
    free(storage); assert(lie_row_reader_close(&r, NULL) == LIE_ROW_OK && !r);
}
static void ready_and_refusal(int fd) {
    lie_row_reader *r = create(fd, WIDTH, "1", 1); seed(r, WIDTH);
    uint32_t ids[SLOTS]; for (unsigned i = 0; i < SLOTS; ++i) ids[i] = i + 2 * SLOTS;
    float *out = malloc((size_t)SLOTS * WIDTH * sizeof(*out)); assert(out);
    memset(out, 0x35, (size_t)SLOTS * WIDTH * sizeof(*out));
    lie_row_ticket t = {77, 88, 99};
    ids[SLOTS - 1] = ROWS;
    assert(lie_row_reader_submit(r, ids, SLOTS, out, (size_t)SLOTS * WIDTH,
                                LIE_ROW_DEMAND, 0, &t) == LIE_ROW_INVALID);
    assert(t.instance == 77 && t.generation == 88 && t.slot == 99);
    for (size_t i = 0; i < (size_t)SLOTS * WIDTH * sizeof(*out); ++i)
        assert(((unsigned char *)out)[i] == 0x35);
    ids[SLOTS - 1] = 3 * SLOTS - 1;
    lie_row_reader_info before = describe(r);
    assert(lie_row_reader_submit(r, ids, SLOTS, out, (size_t)SLOTS * WIDTH,
                                LIE_ROW_DEMAND, 2, &t) == LIE_ROW_OK);
    /* A completely cached large gather publishes READY without worker I/O. */
    lie_row_completion c;
    assert(lie_row_reader_collect(r, t, &c) == LIE_ROW_OK && c.status == LIE_ROW_OK);
    exact(ids, SLOTS, WIDTH, out);
    assert(describe(r).read_calls == before.read_calls);
    assert(describe(r).cache_hits == before.cache_hits + SLOTS);
    free(out); lie_row_reader_destroy(r);
}
static void pending(int fd, bool cancel, bool fail) {
    lie_row_reader *r = create(fd, WIDTH, "1", 1); seed(r, WIDTH);
    uint32_t ids[COUNT]; for (unsigned i = 0; i < SLOTS; ++i) {
        ids[2 * i] = i; ids[2 * i + 1] = i + 2 * SLOTS;
    }
    for (unsigned i = 2 * SLOTS; i < COUNT; ++i) ids[i] = 2 * SLOTS;
    float *storage = malloc((2 * GUARD + (size_t)COUNT * WIDTH) * sizeof(float));
    assert(storage); memset(storage, 0x35, (2 * GUARD + (size_t)COUNT * WIDTH) * sizeof(float));
    float *out = storage + GUARD; lie_row_ticket t;
    hold();
    assert(lie_row_reader_submit(r, ids, COUNT, out, (size_t)COUNT * WIDTH,
                                LIE_ROW_DEMAND, 3, &t) == LIE_ROW_OK);
    reached();
    lie_row_ticket untouched = {77, 88, 99};
    assert(lie_row_reader_submit(r, ids, 1, out, WIDTH, LIE_ROW_DEMAND, 4, &untouched) ==
           LIE_ROW_INVALID && untouched.instance == 77);
    /* A disjoint hit can complete while the first request owns a blocked read. */
    uint32_t other = 2 * SLOTS + 23; float other_out[WIDTH]; lie_row_ticket second;
    assert(lie_row_reader_submit(r, &other, 1, other_out, WIDTH, LIE_ROW_DEMAND, 5,
                                &second) == LIE_ROW_OK);
    assert(wait_for(r, second).status == LIE_ROW_OK); exact(&other, 1, WIDTH, other_out);
    if (cancel) assert(lie_row_reader_cancel(r, t) == LIE_ROW_OK);
    atomic_store(&io_fault, fail);
    if (!cancel && !fail) { atomic_store(&short_read, 1); atomic_store(&interrupts, 2); }
    release();
    lie_row_completion c = wait_for(r, t);
    assert(c.status == (fail ? LIE_ROW_IO : cancel ? LIE_ROW_CANCELLED : LIE_ROW_OK));
    if (fail) assert(c.io_errno == EIO);
    if (!cancel && !fail) exact(ids, COUNT, WIDTH, out);
    guard(storage, WIDTH); exact(&other, 1, WIDTH, other_out);
    assert(!describe(r).active && !describe(r).output_bytes);
    atomic_store(&io_fault, 0); atomic_store(&short_read, 0); atomic_store(&interrupts, 0);
    free(storage); lie_row_reader_destroy(r);
}
int main(void) {
    int fd = private_file(WIDTH), other_fd = private_file(32);
    collision(fd, WIDTH, NULL, false, 1);
    collision(fd, WIDTH, "0", false, 1);
    collision(fd, WIDTH, "invalid", false, 1);
    collision(fd, WIDTH, "1", true, 1);
    collision(fd, WIDTH, "1", true, 8);
    collision(other_fd, 32, "1", false, 1);
    ready_and_refusal(fd);
    pending(fd, false, false); pending(fd, true, false); pending(fd, false, true);
    assert(!close(fd) && !close(other_fd));
    assert(!unsetenv("LIE_DIAG_ROW_CACHE_FIRST"));
    puts("Row cache-first: exact bits, collisions, guards, duplicate/tail, latch, fallback, cancellation and I/O errors pass");
    return 0;
}
