/* SPDX-License-Identifier: MIT */
/* Synthetic files only. No model weights, model forward or GPU. */
#define _GNU_SOURCE
#include "lie/row_reader.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
enum { BASE = 13, DIM = 32, ROWS = 4096 };
static atomic_int fault, attempts, created, joined;
static bool fail(void) {
    return atomic_load(&fault) > 0 && atomic_fetch_add(&attempts, 1) + 1 == atomic_load(&fault);
}
void *__real_malloc(size_t);
void *__real_calloc(size_t, size_t);
int __real_posix_memalign(void **, size_t, size_t);
int __real_pthread_create(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *);
int __real_pthread_join(pthread_t, void **);
void *__wrap_malloc(size_t n) { return fail() ? NULL : __real_malloc(n); }
void *__wrap_calloc(size_t n, size_t s) { return fail() ? NULL : __real_calloc(n, s); }
int __wrap_posix_memalign(void **p, size_t a, size_t n) {
    return fail() ? ENOMEM : __real_posix_memalign(p, a, n);
}
int __wrap_pthread_create(pthread_t *t, const pthread_attr_t *a, void *(*f)(void *), void *c) {
    if (fail())
        return EAGAIN;
    int rc = __real_pthread_create(t, a, f, c);
    if (!rc)
        atomic_fetch_add(&created, 1);
    return rc;
}
int __wrap_pthread_join(pthread_t t, void **out) {
    int rc = __real_pthread_join(t, out);
    if (!rc)
        atomic_fetch_add(&joined, 1);
    return rc;
}
static pthread_mutex_t gate = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t changed = PTHREAD_COND_INITIALIZER;
static bool hold, entered, record;
static off_t held_offset, order[32];
static size_t ordered;
static atomic_int read_fault, interrupts, short_read;
ssize_t __real_pread(int, void *, size_t, off_t);
ssize_t __wrap_pread(int fd, void *out, size_t n, off_t at) {
    pthread_mutex_lock(&gate);
    if (record && ordered < 32)
        order[ordered++] = at;
    if (hold && at == held_offset) {
        entered = true;
        pthread_cond_broadcast(&changed);
        while (hold)
            pthread_cond_wait(&changed, &gate);
    }
    pthread_mutex_unlock(&gate);
    if (atomic_load(&read_fault)) {
        errno = EIO;
        return -1;
    }
    if (atomic_load(&interrupts) > 0) {
        atomic_fetch_sub(&interrupts, 1);
        errno = EINTR;
        return -1;
    }
    if (atomic_load(&short_read) && n > 3)
        n = 3;
    return __real_pread(fd, out, n, at);
}
static void arm(off_t at) {
    pthread_mutex_lock(&gate);
    held_offset = at;
    entered = false;
    hold = true;
    pthread_mutex_unlock(&gate);
}
static void reached(void) {
    struct timespec until;
    clock_gettime(CLOCK_REALTIME, &until);
    until.tv_sec += 5;
    pthread_mutex_lock(&gate);
    while (!entered)
        assert(!pthread_cond_timedwait(&changed, &gate, &until));
    pthread_mutex_unlock(&gate);
}
static void release(void) {
    pthread_mutex_lock(&gate);
    hold = false;
    pthread_cond_broadcast(&changed);
    pthread_mutex_unlock(&gate);
}
static uint16_t code(unsigned row, unsigned col) {
    return (uint16_t)(0x3000 + (row * 37 + col) % 0x4e00);
}
static int file(void) {
    char name[] = "/tmp/lie-row-reader-XXXXXX";
    int fd = mkstemp(name);
    assert(fd >= 0);
    assert(!unlink(name));
    unsigned char data[BASE + ROWS * DIM * 2];
    memset(data, 0, sizeof(data));
    for (unsigned r = 0; r < ROWS; ++r)
        for (unsigned c = 0; c < DIM; ++c) {
            uint16_t bits = code(r, c);
            size_t at = BASE + (r * DIM + c) * 2;
            data[at] = (unsigned char)bits;
            data[at + 1] = (unsigned char)(bits >> 8);
        }
    assert(write(fd, data, sizeof(data)) == (ssize_t)sizeof(data));
    return fd;
}
static lie_row_reader_options options(int fd) {
    lie_row_reader_options o;
    lie_row_reader_options_init(&o);
    o.descriptor = fd;
    o.offset = BASE;
    o.rows = ROWS;
    o.elements = DIM;
    o.readers = 2;
    o.requests = 3;
    o.io = LIE_ROW_BUFFERED;
    o.cache_bytes = ROWS * DIM * 2;
    o.max_rows = 8192;
    o.max_output_bytes = 4u * 1024 * 1024;
    return o;
}
static lie_row_reader *open_reader(lie_row_reader_options o) {
    lie_row_reader *r = NULL;
    assert(lie_row_reader_create(&o, &r) == LIE_ROW_OK);
    return r;
}
static void exact(const uint32_t *ids, size_t n, const float *out) {
    for (size_t i = 0; i < n; ++i)
        for (unsigned j = 0; j < DIM; ++j) {
            uint32_t got;
            memcpy(&got, out + i * DIM + j, 4);
            assert(got == (uint32_t)code(ids[i], j) << 16);
        }
}
static lie_row_completion wait_for(lie_row_reader *r, lie_row_ticket t) {
    lie_row_completion c;
    for (unsigned i = 0; i < 10; ++i) {
        assert(lie_row_reader_drain(r) == LIE_ROW_OK);
        lie_row_status s = lie_row_reader_collect(r, t, &c);
        if (s == LIE_ROW_OK)
            return c;
        assert(s == LIE_ROW_PENDING);
        struct pollfd p = {lie_row_reader_fd(r), POLLIN, 0};
        assert(poll(&p, 1, 5000) > 0);
    }
    assert(!"completion deadline");
    return (lie_row_completion){0};
}
static void gathers(int fd) {
    lie_row_reader_options o = options(fd);
    lie_row_reader *r = open_reader(o);
    const size_t n = 5000;
    uint32_t *ids = malloc(n * sizeof(*ids));
    float *out = malloc(n * DIM * sizeof(*out));
    assert(ids && out);
    for (size_t i = 0; i < n; ++i)
        ids[i] = (uint32_t)((i * 103u) % 2048u);
    lie_row_ticket t;
    assert(lie_row_reader_submit(r, ids, n, out, n * DIM, LIE_ROW_DEMAND, 99, &t) == LIE_ROW_OK);
    lie_row_completion c = wait_for(r, t);
    assert(c.status == LIE_ROW_OK && c.rows == n && c.tag == 99);
    exact(ids, n, out);
    assert(lie_row_reader_collect(r, t, &c) == LIE_ROW_STALE);
    lie_row_reader_info before, after;
    lie_row_reader_describe(r, &before);
    assert(!before.active && !before.output_bytes && before.unique_rows == 2048 &&
           before.read_calls >= 2048);
    assert(lie_row_reader_submit(r, ids, 128, out, n * DIM, LIE_ROW_DEMAND, 100, &t) == LIE_ROW_OK);
    c = wait_for(r, t);
    assert(c.status == LIE_ROW_OK);
    exact(ids, 128, out);
    lie_row_reader_describe(r, &after);
    assert(after.read_calls == before.read_calls && after.wake_signals == before.wake_signals);
    uint32_t invalid = ROWS;
    lie_row_ticket saved = t;
    assert(lie_row_reader_submit(r, &invalid, 1, out, DIM, LIE_ROW_DEMAND, 0, &t) ==
               LIE_ROW_INVALID &&
           !memcmp(&t, &saved, sizeof(t)));
    assert(lie_row_reader_submit(r, NULL, 0, NULL, 0, LIE_ROW_DEMAND, 17, &t) == LIE_ROW_OK);
    c = wait_for(r, t);
    assert(c.status == LIE_ROW_OK && c.elements == 0 && c.tag == 17);
    lie_row_reader_destroy(r);
    free(ids);
    free(out);
}
static void pending_cancel(int fd) {
    lie_row_reader_options o = options(fd);
    o.cache_bytes = 0;
    o.requests = 2;
    lie_row_reader *r = open_reader(o);
    uint32_t a = 0, b = 1;
    float x[DIM], y[DIM];
    memset(x, 0x35, sizeof(x));
    lie_row_ticket first, second, unchanged = {77, 88, 99};
    arm(BASE);
    assert(lie_row_reader_submit(r, &a, 1, x, DIM, LIE_ROW_PREFETCH, 41, &first) == LIE_ROW_OK);
    reached();
    lie_row_completion c = {0}, saved = c;
    assert(lie_row_reader_collect(r, first, &c) == LIE_ROW_PENDING &&
           !memcmp(&c, &saved, sizeof(c)));
    assert(lie_row_reader_submit(r, &b, 1, y, DIM, LIE_ROW_PREFETCH, 42, &unchanged) ==
           LIE_ROW_LIMIT);
    assert(unchanged.instance == 77 && unchanged.generation == 88 && unchanged.slot == 99);
    assert(lie_row_reader_submit(r, &b, 1, x, DIM, LIE_ROW_DEMAND, 42, &second) == LIE_ROW_INVALID);
    assert(lie_row_reader_submit(r, &b, 1, y, DIM, LIE_ROW_DEMAND, 42, &second) == LIE_ROW_OK);
    c = wait_for(r, second);
    assert(c.status == LIE_ROW_OK && c.tag == 42);
    exact(&b, 1, y); /* Other work completes while first is held. */
    lie_row_reader_info info;
    lie_row_reader_describe(r, &info);
    assert(info.active == 1 && info.output_bytes == sizeof(x));
    assert(lie_row_reader_cancel(r, first) == LIE_ROW_OK);
    assert(lie_row_reader_collect(r, first, &c) == LIE_ROW_PENDING);
    assert(lie_row_reader_submit(r, &b, 1, x, DIM, LIE_ROW_DEMAND, 0, &second) == LIE_ROW_INVALID);
    release();
    c = wait_for(r, first);
    assert(c.status == LIE_ROW_CANCELLED);
    assert(lie_row_reader_cancel(r, first) == LIE_ROW_STALE);
    assert(lie_row_reader_submit(r, &b, 1, x, DIM, LIE_ROW_DEMAND, 9, &second) == LIE_ROW_OK);
    assert(lie_row_reader_collect(r, first, &c) == LIE_ROW_STALE);
    c = wait_for(r, second);
    assert(c.status == LIE_ROW_OK);
    lie_row_reader_destroy(r);
    r = open_reader(o);
    assert(lie_row_reader_collect(r, second, &c) == LIE_ROW_STALE);
    lie_row_reader_destroy(r);
}
static void priority_and_failures(int fd) {
    lie_row_reader_options o = options(fd);
    o.cache_bytes = 0;
    o.readers = 1;
    lie_row_reader *r = open_reader(o);
    uint32_t ids[] = {3, 4, 5};
    float values[3][DIM];
    lie_row_ticket t[3];
    pthread_mutex_lock(&gate);
    ordered = 0;
    record = true;
    pthread_mutex_unlock(&gate);
    arm(BASE + ids[0] * DIM * 2);
    assert(lie_row_reader_submit(r, ids, 1, values[0], DIM, LIE_ROW_PREFETCH, 0, t) == LIE_ROW_OK);
    reached();
    assert(lie_row_reader_submit(r, ids + 1, 1, values[1], DIM, LIE_ROW_PREFETCH, 1, t + 1) ==
           LIE_ROW_OK);
    assert(lie_row_reader_submit(r, ids + 2, 1, values[2], DIM, LIE_ROW_DEMAND, 2, t + 2) ==
           LIE_ROW_OK);
    release();
    for (unsigned i = 0; i < 3; ++i)
        assert(wait_for(r, t[i]).status == LIE_ROW_OK);
    pthread_mutex_lock(&gate);
    record = false;
    assert(ordered == 3 && order[0] == BASE + 3 * DIM * 2 && order[1] == BASE + 5 * DIM * 2 &&
           order[2] == BASE + 4 * DIM * 2);
    pthread_mutex_unlock(&gate);
    atomic_store(&read_fault, 1);
    assert(lie_row_reader_submit(r, ids, 1, values[0], DIM, LIE_ROW_DEMAND, 3, t) == LIE_ROW_OK);
    lie_row_completion c = wait_for(r, t[0]);
    assert(c.status == LIE_ROW_IO && c.io_errno == EIO);
    atomic_store(&read_fault, 0);
    atomic_store(&short_read, 1);
    atomic_store(&interrupts, 2);
    assert(lie_row_reader_submit(r, ids, 1, values[0], DIM, LIE_ROW_DEMAND, 4, t) == LIE_ROW_OK);
    c = wait_for(r, t[0]);
    assert(c.status == LIE_ROW_OK);
    exact(ids, 1, values[0]);
    atomic_store(&short_read, 0);
    arm(BASE + ids[0] * DIM * 2);
    assert(lie_row_reader_submit(r, ids, 1, values[0], DIM, LIE_ROW_DEMAND, 5, t) == LIE_ROW_OK);
    reached();
    memset(values[1], 0x42, sizeof(values[1]));
    float saved[DIM];
    memcpy(saved, values[1], sizeof(saved));
    assert(lie_row_reader_submit(r, ids + 1, 1, values[1], DIM, LIE_ROW_PREFETCH, 6, t + 1) ==
           LIE_ROW_OK);
    assert(lie_row_reader_cancel(r, t[1]) == LIE_ROW_OK);
    assert(wait_for(r, t[1]).status == LIE_ROW_CANCELLED);
    assert(!memcmp(saved, values[1], sizeof(saved)));
    release();
    assert(wait_for(r, t[0]).status == LIE_ROW_OK);
    lie_row_reader_destroy(r);
}
static void allocation_failures(int fd) {
    lie_row_reader_options o = options(fd);
    bool success = false;
    for (int n = 1; n < 20; ++n) {
        lie_row_reader *r = (lie_row_reader *)(uintptr_t)1;
        atomic_store(&attempts, 0);
        atomic_store(&fault, n);
        lie_row_status s = lie_row_reader_create(&o, &r);
        atomic_store(&fault, 0);
        if (s == LIE_ROW_OK) {
            lie_row_reader_destroy(r);
            success = true;
            break;
        }
        assert(s == LIE_ROW_LIMIT && r == (lie_row_reader *)(uintptr_t)1);
        assert(atomic_load(&created) == atomic_load(&joined));
    }
    assert(success);
    lie_row_reader *r = open_reader(o);
    uint32_t id = 1;
    float values[DIM];
    memset(values, 0x35, sizeof(values));
    for (int n = 1; n <= 3; ++n) {
        lie_row_ticket t = {77, 88, 99};
        atomic_store(&attempts, 0);
        atomic_store(&fault, n);
        lie_row_status s = lie_row_reader_submit(r, &id, 1, values, DIM, LIE_ROW_DEMAND, 0, &t);
        atomic_store(&fault, 0);
        assert(s == LIE_ROW_LIMIT && t.instance == 77 && t.generation == 88 && t.slot == 99);
        for (size_t i = 0; i < sizeof(values); ++i)
            assert(((unsigned char *)values)[i] == 0x35);
    }
    lie_row_reader_info info;
    lie_row_reader_describe(r, &info);
    assert(!info.active && !info.output_bytes);
    lie_row_reader_destroy(r);
    o.max_owned_bytes = 1;
    r = NULL;
    assert(lie_row_reader_create(&o, &r) == LIE_ROW_LIMIT && !r);
}
static atomic_bool destroy_entered, destroy_done;
static void *destroy_pending(void *r) {
    atomic_store(&destroy_entered, true);
    lie_row_reader_destroy(r);
    atomic_store(&destroy_done, true);
    return NULL;
}
static void close_pending(int fd) {
    lie_row_reader_options o = options(fd);
    o.cache_bytes = 0;
    lie_row_reader *r = open_reader(o);
    uint32_t id = 0;
    float out[DIM];
    lie_row_ticket t;
    arm(BASE);
    assert(lie_row_reader_submit(r, &id, 1, out, DIM, LIE_ROW_DEMAND, 0, &t) == LIE_ROW_OK);
    reached();
    pthread_t thread;
    assert(!pthread_create(&thread, NULL, destroy_pending, r));
    while (!atomic_load(&destroy_entered))
        sched_yield();
    assert(!atomic_load(&destroy_done));
    release();
    assert(!pthread_join(thread, NULL) && atomic_load(&destroy_done));
}
static void direct_tail(int fd) {
    lie_row_reader_options o = options(fd);
    o.io = LIE_ROW_DIRECT_REQUIRED;
    o.cache_bytes = 0;
    lie_row_reader *r = NULL;
    lie_row_status s = lie_row_reader_create(&o, &r);
    if (s == LIE_ROW_IO) {
        puts("Direct-I/O fixture unavailable on this filesystem");
        return;
    }
    assert(s == LIE_ROW_OK);
    uint32_t id = ROWS - 1;
    float out[DIM];
    lie_row_ticket t;
    assert(lie_row_reader_submit(r, &id, 1, out, DIM, LIE_ROW_DEMAND, 0, &t) == LIE_ROW_OK);
    lie_row_completion c;
    assert(lie_row_reader_wait(r, t, &c) == LIE_ROW_OK && c.status == LIE_ROW_OK);
    exact(&id, 1, out);
    lie_row_reader_info info;
    lie_row_reader_describe(r, &info);
    assert(info.direct);
    lie_row_reader_destroy(r);
    puts("Direct-I/O unaligned row at file tail: exact");
}
int main(void) {
    int fd = file();
    gathers(fd);
    pending_cancel(fd);
    priority_and_failures(fd);
    allocation_failures(fd);
    close_pending(fd);
    direct_tail(fd);
    close(fd);
    assert(atomic_load(&created) == atomic_load(&joined));
    puts("C17 row reader: bounded async tickets, priority, cancellation, faults, stale generations "
         "and retirement PASS; HOST NOT-INFERENCE");
}
