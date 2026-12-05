/* SPDX-License-Identifier: MIT */
/* Synthetic files only. No model weights, model forward or GPU. */
#define _GNU_SOURCE
#include "lie/row_reader.h"
#include "lie/row_stage.h"
#include "lie/qwen_preparation.h"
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
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
enum { BASE = 13, DIM = 32, ROWS = 4096 };
static atomic_int fault, attempts, created, joined;
static int advice_error, advice_source = -1;
static unsigned advice_calls;
int __real_posix_fadvise(int, off_t, off_t, int);
int __wrap_posix_fadvise(int fd, off_t offset, off_t length, int advice) {
    assert(LIE_ROW_RANDOM_ACCESS);
    assert(offset == 0 && length == 0 && advice == POSIX_FADV_RANDOM);
    assert(fd >= 0 && fd != advice_source);
    if (advice_source >= 0) {
        struct stat caller, owned;
        assert(!fstat(advice_source, &caller) && !fstat(fd, &owned));
        assert(caller.st_dev == owned.st_dev && caller.st_ino == owned.st_ino);
    }
    ++advice_calls;
    return advice_error ? advice_error : __real_posix_fadvise(fd, offset, length, advice);
}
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
    assert(c.submitted_ns && c.ready_ns >= c.submitted_ns);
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

static void reap_stage(lie_row_stage *stage, lie_row_reader *reader, lie_row_status expected) {
    bool saw_error = false;
    for (unsigned i = 0; i < 20; ++i) {
        assert(lie_row_reader_drain(reader) == LIE_ROW_OK);
        int error = 0;
        lie_row_status rc = lie_row_stage_reap(stage, &error);
        if (rc == LIE_ROW_IO) {
            assert(error == EIO);
            saw_error = true;
        } else
            assert(rc == LIE_ROW_OK);
        lie_row_stage_info info;
        lie_row_stage_describe(stage, &info);
        if (!info.pending) {
            assert(saw_error == (expected == LIE_ROW_IO));
            return;
        }
        struct pollfd p = {lie_row_reader_fd(reader), POLLIN, 0};
        assert(poll(&p, 1, 5000) > 0);
    }
    assert(!"stage drain deadline");
}
static void stage_ready(lie_row_stage *stage, lie_row_reader *reader, lie_row_ticket ticket,
                        lie_row_status expected) {
    for (unsigned i = 0; i < 20; ++i) {
        assert(lie_row_reader_drain(reader) == LIE_ROW_OK);
        int error = 0;
        lie_row_status rc = lie_row_stage_poll(stage, ticket, &error);
        if (rc != LIE_ROW_PENDING) {
            assert(rc == expected);
            if (rc == LIE_ROW_IO)
                assert(error == EIO);
            return;
        }
        struct pollfd p = {lie_row_reader_fd(reader), POLLIN, 0};
        assert(poll(&p, 1, 5000) > 0);
    }
    assert(!"stage ready deadline");
}
static void *destroy_stage_pending(void *stage) {
    atomic_store(&destroy_entered, true);
    lie_row_stage_destroy(stage);
    atomic_store(&destroy_done, true);
    return NULL;
}
static void stage_owner_resume_timing(int fd) {
    lie_row_reader_options ro = options(fd);
    ro.cache_bytes = 0;
    ro.requests = 3;
    lie_row_reader *reader = open_reader(ro);
    lie_row_stage_options so;
    lie_row_stage_options_init(&so);
    so.reader = reader;
    lie_row_stage *stage = NULL;
    assert(lie_row_stage_create(&so, &stage) == LIE_ROW_OK);
    lie_row_stage_key key = {1, 17, 1, 1, 0, 1};
    uint32_t id = 7;
    float output[DIM] = {0};
    lie_row_ticket ticket;
    assert(lie_row_stage_submit(stage, &key, &id, 1, &ticket) == LIE_ROW_OK);
    assert(lie_row_stage_copy_start(stage, ticket, &key, &id, 1, output, DIM) == LIE_ROW_OK);
    struct pollfd ready = {lie_row_reader_fd(reader), POLLIN, 0};
    assert(poll(&ready, 1, 5000) > 0);
    /* The worker has signalled READY. Delay the owner deliberately to prove
     * that this interval is excluded from the reader-active measurement. */
    struct timespec delay = {.tv_nsec = 20000000};
    assert(nanosleep(&delay, NULL) == 0);
    lie_row_completion c = {0};
    assert(lie_row_stage_copy_finish(stage, ticket, false, &c) == LIE_ROW_OK);
    assert(c.status == LIE_ROW_OK && c.submitted_ns && c.ready_ns >= c.submitted_ns);
    lie_row_stage_info info;
    assert(lie_row_stage_describe(stage, &info) == LIE_ROW_OK);
    assert(info.timing_valid && info.timed_reads == 1 &&
           info.reader_active_ns == c.ready_ns - c.submitted_ns &&
           info.owner_resume_ns >= 10000000);
    exact(&id, 1, output);
    lie_row_stage_destroy(stage);
    lie_row_reader_destroy(reader);
}
static void staging(int fd) {
    lie_row_reader_options ro = options(fd);
    ro.cache_bytes = 0;
    ro.requests = 3;
    lie_row_reader *reader = open_reader(ro);
    lie_row_stage_options o;
    lie_row_stage_options_init(&o);
    o.reader = reader;
    lie_row_stage *stage = NULL;
    o.slots = 3;
    assert(lie_row_stage_create(&o, &stage) == LIE_ROW_INVALID && !stage);
    o.slots = 2;
    atomic_store(&fault, 1);
    atomic_store(&attempts, 0);
    assert(lie_row_stage_create(&o, &stage) == LIE_ROW_LIMIT && !stage);
    atomic_store(&fault, 0);
    assert(lie_row_stage_create(&o, &stage) == LIE_ROW_OK);
    lie_row_stage_info empty, info;
    lie_row_stage_describe(stage, &empty);
    lie_row_stage_key a = {1, 7, 1, 3, 0, 1}, b = {1, 7, 1, 3, 1, 2};
    uint32_t ids[] = {0, 1, 2};
    lie_row_ticket t[3];
    float demand[DIM];
    arm(BASE);
    assert(lie_row_stage_submit(stage, &a, ids, 1, t) == LIE_ROW_OK);
    reached();
    assert(lie_row_stage_submit(stage, &b, ids + 1, 1, t + 1) == LIE_ROW_OK);
    /* A required legacy read retains its own slot while both prepared plans
     * exist; the second reader can make unrelated progress with the first held. */
    assert(lie_row_reader_submit(reader, ids + 2, 1, demand, DIM, LIE_ROW_DEMAND, 0, t + 2) ==
           LIE_ROW_OK);
    assert(wait_for(reader, t[2]).status == LIE_ROW_OK);
    exact(ids + 2, 1, demand);
    assert(lie_row_stage_poll(stage, t[0], NULL) == LIE_ROW_PENDING);
    stage_ready(stage, reader, t[1], LIE_ROW_OK);
    lie_row_stage_view view = {0}, saved = view;
    lie_row_stage_key bad = b;
    for (unsigned field = 0; field < 6; ++field) {
        bad = b;
        switch (field) {
        case 0:
            ++bad.model;
            break;
        case 1:
            ++bad.sequence;
            break;
        case 2:
            ++bad.generation;
            break;
        case 3:
            ++bad.revision;
            break;
        case 4:
            bad.begin = 0;
            break;
        default:
            ++bad.end;
        }
        assert(lie_row_stage_claim(stage, t[1], &bad, ids + 1, 1, &view) == LIE_ROW_STALE);
        assert(!memcmp(&view, &saved, sizeof(view)));
    }
    assert(lie_row_stage_claim(stage, t[1], &b, ids + 2, 1, &view) == LIE_ROW_STALE);
    ids[1] = 91; // The pool copied IDs before submission.
    uint32_t original = 1;
    assert(lie_row_stage_claim(stage, t[1], &b, &original, 1, &view) == LIE_ROW_OK);
    assert(view.count == 1 && view.elements == DIM && view.rows[0] == 1);
    exact(&original, 1, view.values);
    assert(lie_row_stage_claim(stage, t[1], &b, &original, 1, &view) == LIE_ROW_STALE);
    lie_row_stage_describe(stage, &info);
    assert(info.active == 2 && info.claimed == 1 && info.pending == 1);
    lie_row_ticket untouched = {77, 88, 99};
    bad = b;
    ++bad.sequence;
    assert(lie_row_stage_submit(stage, &bad, ids + 2, 1, &untouched) == LIE_ROW_LIMIT &&
           untouched.instance == 77);
    assert(lie_row_stage_release(stage, t[1]) == LIE_ROW_OK);
    assert(lie_row_stage_release(stage, t[1]) == LIE_ROW_STALE);
    assert(lie_row_stage_release(stage, t[0]) == LIE_ROW_PENDING);
    assert(lie_row_stage_poll(stage, t[0], NULL) == LIE_ROW_STALE);
    lie_row_stage_describe(stage, &info);
    assert(info.active == 1 && info.pending == 1 && info.owned_bytes > empty.owned_bytes);
    release();
    reap_stage(stage, reader, LIE_ROW_OK);
    lie_row_stage_describe(stage, &info);
    assert(!info.active && !info.pending && info.owned_bytes == empty.owned_bytes);
    assert(info.consumed == 1 && info.discarded == 1);
    /* Reused keys get distinct reader generations, and all owned allocation
     * failures (IDs, F32, reader jobs/copies/hash) preserve the admission ticket. */
    for (int n = 1; n <= 5; ++n) {
        atomic_store(&fault, n);
        atomic_store(&attempts, 0);
        untouched = (lie_row_ticket){77, 88, 99};
        lie_row_status rc = lie_row_stage_submit(stage, &a, ids + 2, 1, &untouched);
        atomic_store(&fault, 0);
        assert(rc == LIE_ROW_LIMIT && untouched.instance == 77 && untouched.generation == 88);
        lie_row_stage_describe(stage, &info);
        assert(!info.active && info.owned_bytes == empty.owned_bytes);
    }
    atomic_store(&read_fault, 1);
    assert(lie_row_stage_submit(stage, &a, ids + 2, 1, t) == LIE_ROW_OK);
    stage_ready(stage, reader, t[0], LIE_ROW_IO);
    assert(lie_row_stage_claim(stage, t[0], &a, ids + 2, 1, &view) == LIE_ROW_IO);
    assert(lie_row_stage_release(stage, t[0]) == LIE_ROW_OK);
    atomic_store(&read_fault, 0);
    arm(BASE + ids[2] * DIM * 2);
    assert(lie_row_stage_submit(stage, &a, ids + 2, 1, t) == LIE_ROW_OK);
    reached();
    assert(lie_row_stage_release(stage, t[0]) == LIE_ROW_PENDING);
    atomic_store(&read_fault, 1);
    release();
    reap_stage(stage, reader, LIE_ROW_IO);
    atomic_store(&read_fault, 0);
    lie_row_stage_describe(stage, &info);
    assert(!info.active && info.io_failures == 2);
    lie_row_stage_destroy(stage);
    o.max_bytes = empty.owned_bytes + DIM * sizeof(float) + sizeof(uint32_t);
    assert(lie_row_stage_create(&o, &stage) == LIE_ROW_OK);
    assert(lie_row_stage_submit(stage, &a, ids, 2, &untouched) == LIE_ROW_LIMIT);
    arm(BASE + ids[2] * DIM * 2);
    assert(lie_row_stage_submit(stage, &a, ids + 2, 1, t) == LIE_ROW_OK);
    reached();
    /* Transfer sole ownership to a closing caller while a real read is held.
     * No stage API is used by the test thread after that transfer. */
    atomic_store(&destroy_entered, false);
    atomic_store(&destroy_done, false);
    pthread_t closing;
    assert(!pthread_create(&closing, NULL, destroy_stage_pending, stage));
    while (!atomic_load(&destroy_entered))
        sched_yield();
    assert(!atomic_load(&destroy_done));
    release();
    assert(!pthread_join(closing, NULL) && atomic_load(&destroy_done));
    lie_row_reader_destroy(reader);
    puts("C17 row staging: identities/frontiers/generations, exact rows, pinned views, "
         "cancellation retention and faults PASS");
}
static void prepared(lie_qwen_preparation *p, lie_row_reader *r, uint64_t ticket) {
    for (unsigned n = 0; n < 30; ++n) {
        uint32_t outstanding;
        assert(lie_qwen_preparation_progress(p, &outstanding, NULL) == LIE_OK && outstanding);
        bool ready = false;
        assert(lie_qwen_preparation_ready(p, ticket, &ready, NULL) == LIE_OK);
        if (ready) return;
        struct pollfd fd = {lie_row_reader_fd(r), POLLIN, 0};
        assert(poll(&fd, 1, 1000) > 0);
    }
    assert(!"preparation deadline");
}
static void preparation(int fd) {
    lie_row_reader_options ro = options(fd);
    ro.cache_bytes = 0; ro.requests = 3;
    lie_row_reader *r = open_reader(ro);
    lie_row_stage_options so;
    lie_row_stage_options_init(&so); so.reader = r;
    lie_row_stage *stage = NULL;
    assert(lie_row_stage_create(&so, &stage) == LIE_ROW_OK);
    lie_qwen_preparation_options o;
    lie_qwen_preparation_options_init(&o);
    o.reader = r; o.stage = stage; o.model = 91; o.context = 4096;
    o.vocabulary = 512; o.max_chunk = 8;
    o.ngram.order = 2; o.ngram.heads_per_order = 1; o.ngram.eos_token = 99;
    o.ngram.multipliers[0] = 1; o.ngram.vocab[0] = 128;
    lie_qwen_preparation *p = NULL;
    lie_qwen_preparation_options bad = o; bad.max_chunk = UINT32_MAX;
    assert(lie_qwen_preparation_create(&bad, &p, NULL) == LIE_INVALID && !p);
    bad = o; bad.max_owned_bytes = 1;
    assert(lie_qwen_preparation_create(&bad, &p, NULL) == LIE_UNSUPPORTED && !p);
    /* A stage can fit while its borrowed reader cannot. Refuse the capability
     * before accepting jobs, rather than reporting permanent queue pressure. */
    lie_row_reader_info baseline;
    assert(lie_row_reader_describe(r, &baseline) == LIE_ROW_OK);
    for (unsigned limit = 0; limit < 3; ++limit) {
        lie_row_reader_options small = ro;
        if (limit == 0) small.max_rows = 3;
        if (limit == 1) small.max_output_bytes = 8 * DIM * sizeof(float) - 1;
        if (limit == 2) small.max_owned_bytes = baseline.owned_bytes + 1;
        lie_row_reader *bounded = open_reader(small);
        lie_row_stage_options small_stage = so; small_stage.reader = bounded;
        lie_row_stage *bounded_stage = NULL;
        assert(lie_row_stage_create(&small_stage, &bounded_stage) == LIE_ROW_OK);
        bad = o; bad.reader = bounded; bad.stage = bounded_stage;
        assert(lie_qwen_preparation_create(&bad, &p, NULL) == LIE_UNSUPPORTED && !p);
        lie_row_stage_destroy(bounded_stage); lie_row_reader_destroy(bounded);
    }
    assert(lie_qwen_preparation_create(&o, &p, NULL) == LIE_OK);
    lie_qwen_preparation_sequence a = {0}, b = {0}, c = {0};
    assert(lie_qwen_preparation_sequence_open(p, &a, NULL) == LIE_OK);
    assert(lie_qwen_preparation_sequence_open(p, &b, NULL) == LIE_OK);
    assert(lie_qwen_preparation_sequence_open(p, &c, NULL) == LIE_OK);
    assert(a.sequence != b.sequence && a.sequence != c.sequence);
    int32_t h = -1, ids[] = {7, 11, 13};
    uint64_t t[2], untouched = 777;
    arm(BASE + 7 * DIM * 2);
    assert(lie_qwen_preparation_submit(p, &a, 0, &h, 1, ids, 1, t, NULL) == LIE_OK);
    reached();
    assert(lie_qwen_preparation_submit(p, &b, 0, &h, 1, ids + 1, 1, t + 1, NULL) == LIE_OK);
    assert(lie_qwen_preparation_submit(p, &c, 0, &h, 1, ids + 2, 1, &untouched, NULL) == LIE_RESOURCE_LIMIT);
    assert(untouched == 777);
    prepared(p, r, t[1]);
    bool ready = true;
    assert(lie_qwen_preparation_ready(p, t[0], &ready, NULL) == LIE_OK && !ready);
    lie_row_stage_key key = {0}; lie_row_ticket row = {0};
    lie_qwen_preparation_sequence stale = b;
    ++stale.generation;
    assert(lie_qwen_preparation_select(p, &stale, 0, &h, 1, t[1], &key, &row, NULL) == LIE_INVALID);
    assert(!key.model && !row.instance);
    int32_t wrong_history = 42;
    assert(lie_qwen_preparation_select(p, &b, 0, &wrong_history, 1, t[1], &key, &row, NULL) == LIE_INVALID);
    assert(lie_qwen_preparation_select(p, &b, 0, &h, 1, t[1], &key, &row, NULL) == LIE_OK);
    assert(lie_qwen_preparation_mark_bound(p, &stale, t[1], NULL) == LIE_INVALID);
    assert(!lie_qwen_preparation_bound_ticket(p, 0));
    assert(lie_qwen_preparation_mark_bound(p, &b, t[1], NULL) == LIE_OK);
    assert(lie_qwen_preparation_bound_ticket(p, b.sequence) == t[1]);
    assert(!lie_qwen_preparation_bound_ticket(p, a.sequence));
    assert(!lie_qwen_preparation_clear_bound(p, t[0]));
    assert(lie_qwen_preparation_release(p, t[1], NULL) == LIE_INVALID);
    assert(lie_qwen_preparation_invalidate(p, &b, false, NULL) == LIE_INVALID);
    assert(lie_qwen_preparation_sequence_close(p, &b, NULL) == LIE_INVALID);
    assert(lie_qwen_preparation_bound_ticket(p, b.sequence) == t[1] && b.revision == 1);
    /* 11 and139 hash to the same physical row. Exact token identity is still
     * required, even after caller storage changes or a copied epoch is stale. */
    ids[1] = 139;
    assert(lie_qwen_preparation_match(p, &b, 0, &h, 1, ids + 1, 1, NULL) == LIE_INVALID);
    ids[1] = 11;
    assert(lie_qwen_preparation_match(p, &b, 0, &h, 1, ids + 1, 1, NULL) == LIE_OK);
    uint32_t physical = 11; lie_row_stage_view view;
    assert(lie_row_stage_claim(stage, row, &key, &physical, 1, &view) == LIE_ROW_OK);
    exact(&physical, 1, view.values);
    assert(lie_row_stage_release(stage, row) == LIE_ROW_OK);
    assert(lie_qwen_preparation_confirm(p, &b, 1, ids + 1, 1, NULL) == LIE_OK && b.revision == 2);
    assert(lie_qwen_preparation_bound_ticket(p, b.sequence) == t[1]);
    assert(lie_qwen_preparation_clear_bound(p, t[1]));
    assert(!lie_qwen_preparation_bound_ticket(p, 0));
    assert(lie_qwen_preparation_release(p, t[1], NULL) == LIE_OK);
    lie_qwen_preparation_info info;
    assert(lie_qwen_preparation_describe(p, &info) == LIE_OK && info.consumed == 1 &&
           info.consumed_bytes == DIM * sizeof(float) && info.timing_valid &&
           info.timed_reads == 1 && info.reader_active_ns > 0);
    uint64_t completed_wait = info.observed_wait_ns;
    /* Restore/cancel changes identity and drops token borrows immediately;
     * the issued read remains charged until its actual completion. */
    stale = a;
    assert(lie_qwen_preparation_invalidate(p, &a, true, NULL) == LIE_OK);
    assert(a.generation == stale.generation + 1 && a.revision == stale.revision + 1);
    assert(lie_qwen_preparation_submit(p, &stale, 0, &h, 1, ids, 1, &untouched, NULL) == LIE_INVALID);
    assert(lie_qwen_preparation_sequence_close(p, &stale, NULL) == LIE_INVALID);
    assert(lie_qwen_preparation_ready(p, t[0], &ready, NULL) == LIE_INVALID);
    uint32_t outstanding = 0;
    assert(lie_qwen_preparation_progress(p, &outstanding, NULL) == LIE_OK && outstanding == 1);
    assert(lie_qwen_preparation_sequence_close(p, &a, NULL) == LIE_OK && !a.sequence);
    assert(lie_qwen_preparation_sequence_open(p, &a, NULL) == LIE_OK && a.sequence != stale.sequence);
    release();
    for (unsigned n = 0; n < 30 && outstanding; ++n) {
        struct pollfd f = {lie_row_reader_fd(r), POLLIN, 0};
        assert(poll(&f, 1, 1000) > 0);
        assert(lie_qwen_preparation_progress(p, &outstanding, NULL) == LIE_OK);
    }
    assert(!outstanding);
    /* Refused allocations on an empty pool are errors, never an endless
     * queue-full wait. Both copied plans and staged/reader allocations fail. */
    for (int n = 1; n <= 7; ++n) {
        atomic_store(&fault, n); atomic_store(&attempts, 0);
        assert(lie_qwen_preparation_submit(p, &a, 0, &h, 1, ids, 1, &untouched, NULL) == LIE_BACKEND_FAILED);
        atomic_store(&fault, 0);
        assert(untouched == 777);
        assert(lie_qwen_preparation_progress(p, &outstanding, NULL) == LIE_OK && !outstanding);
    }
    arm(BASE + 7 * DIM * 2);
    assert(lie_qwen_preparation_submit(p, &a, 0, &h, 1, ids, 1, t, NULL) == LIE_OK);
    reached();
    assert(lie_qwen_preparation_sequence_close(p, &a, NULL) == LIE_OK);
    atomic_store(&read_fault, 1); release();
    lie_status rc = LIE_OK;
    outstanding = 1;
    for (unsigned n = 0; n < 30 && outstanding; ++n) {
        struct pollfd f = {lie_row_reader_fd(r), POLLIN, 0};
        assert(poll(&f, 1, 1000) > 0);
        rc = lie_qwen_preparation_progress(p, &outstanding, NULL);
    }
    atomic_store(&read_fault, 0);
    assert(!outstanding && rc == LIE_BACKEND_FAILED);
    assert(lie_qwen_preparation_describe(p, &info) == LIE_OK && info.io_failures == 1 && !info.tickets);
    assert(info.submitted == 3 && info.discarded == 2 &&
           info.discarded_bytes == 2 * DIM * sizeof(float) && info.observed_wait_ns > completed_wait);
    assert(lie_qwen_preparation_sequence_close(p, &b, NULL) == LIE_OK);
    assert(lie_qwen_preparation_sequence_close(p, &c, NULL) == LIE_OK);
    lie_qwen_preparation_destroy(p);
    lie_row_stage_destroy(stage); lie_row_reader_destroy(r);
    puts("C17 physical preparation: held I/O peer progress, exact tokens despite hash collision, "
         "generation/restore/cancel retirement and late errors PASS");
}
static void consume_prepared(lie_qwen_preparation *p, lie_row_stage *stage,
    lie_qwen_preparation_sequence *seq, uint64_t ticket, uint32_t begin,
    int32_t history, int32_t token) {
    lie_row_stage_key key; lie_row_ticket row; lie_row_stage_view view;
    assert(lie_qwen_preparation_select(p, seq, begin, &history, 1, ticket, &key, &row, NULL) == LIE_OK);
    assert(lie_qwen_preparation_match(p, seq, begin, &history, 1, &token, 1, NULL) == LIE_OK);
    uint32_t physical = (uint32_t)token % 128;
    assert(lie_row_stage_claim(stage, row, &key, &physical, 1, &view) == LIE_ROW_OK);
    exact(&physical, 1, view.values);
    assert(lie_row_stage_release(stage, row) == LIE_ROW_OK);
    assert(lie_qwen_preparation_confirm(p, seq, begin + 1, &token, 1, NULL) == LIE_OK);
}
static void preparation_lookahead(int fd, unsigned mode) {
    lie_row_reader_options ro = options(fd); ro.cache_bytes = 0; ro.requests = 3;
    lie_row_reader *r = open_reader(ro);
    lie_row_stage_options so; lie_row_stage_options_init(&so); so.reader = r;
    lie_row_stage *stage = NULL; assert(lie_row_stage_create(&so, &stage) == LIE_ROW_OK);
    lie_qwen_preparation_options o; lie_qwen_preparation_options_init(&o);
    o.reader = r; o.stage = stage; o.model = 92; o.context = 128; o.vocabulary = 512; o.max_chunk = 8;
    o.ngram.order = 2; o.ngram.heads_per_order = 1; o.ngram.eos_token = 99;
    o.ngram.multipliers[0] = 1; o.ngram.vocab[0] = 128;
    lie_qwen_preparation *p = NULL;
    assert(lie_qwen_preparation_create(&o, &p, NULL) == LIE_OK);
    lie_qwen_preparation_sequence seq = {0}, peer = {0};
    assert(lie_qwen_preparation_sequence_open(p, &seq, NULL) == LIE_OK);
    assert(lie_qwen_preparation_sequence_open(p, &peer, NULL) == LIE_OK);
    int32_t h = -1, prefix[2] = {7, 11};
    uint64_t parent = 0, next = 777;
    assert(lie_qwen_preparation_submit(p, &seq, 0, &h, 1, prefix, 1, &parent, NULL) == LIE_OK);
    prepared(p, r, parent);
    prefix[0] = 135; /* Same physical hash, different actual parent token. */
    assert(lie_qwen_preparation_lookahead(p, &seq, parent, prefix, 2, NULL) == LIE_INVALID);
    prefix[0] = 7;
    lie_qwen_preparation_info info;
    if (!mode) {
        for (int n = 1; n <= 7; ++n) {
            atomic_store(&fault, n); atomic_store(&attempts, 0);
            lie_status refused = lie_qwen_preparation_lookahead(p, &seq, parent, prefix, 2, NULL);
            atomic_store(&fault, 0);
            assert(refused == LIE_BACKEND_FAILED || refused == LIE_RESOURCE_LIMIT);
            assert(lie_qwen_preparation_describe(p, &info) == LIE_OK &&
                   info.tickets == 1 && info.submitted == 1 && !info.io_outstanding);
        }
    }
    arm(BASE + 11 * DIM * 2);
    assert(lie_qwen_preparation_lookahead(p, &seq, parent, prefix, 2, NULL) == LIE_OK);
    reached(); /* Next-chunk real file I/O started before current consumption. */
    assert(lie_qwen_preparation_lookahead(p, &seq, parent, prefix, 2, NULL) == LIE_INVALID);
    assert(lie_qwen_preparation_submit(p, &seq, 1, prefix, 1, prefix + 1, 1, &next, NULL) == LIE_INVALID);
    assert(next == 777 && seq.revision == 1);
    assert(lie_qwen_preparation_submit(p, &peer, 0, &h, 1, prefix, 1, &next, NULL) == LIE_RESOURCE_LIMIT);
    assert(next == 777);
    uint32_t outstanding = 0;
    assert(lie_qwen_preparation_progress(p, &outstanding, NULL) == LIE_OK && outstanding == 2);
    if (!mode) {
        consume_prepared(p, stage, &seq, parent, 0, h, prefix[0]);
        assert(seq.revision == 2);
        assert(lie_qwen_preparation_submit(p, &seq, 1, prefix, 1, prefix + 1, 1, &next, NULL) == LIE_INVALID);
        assert(lie_qwen_preparation_release(p, parent, NULL) == LIE_OK);
        prefix[1] = 139;
        assert(lie_qwen_preparation_submit(p, &seq, 1, prefix, 1, prefix + 1, 1, &next, NULL) == LIE_INVALID);
        prefix[1] = 11;
        int32_t wrong_history = 42;
        assert(lie_qwen_preparation_submit(p, &seq, 1, &wrong_history, 1, prefix + 1, 1, &next, NULL) == LIE_INVALID);
        assert(next == 777);
        assert(lie_qwen_preparation_submit(p, &seq, 1, prefix, 1, prefix + 1, 1, &next, NULL) == LIE_OK);
        bool ready = true;
        assert(lie_qwen_preparation_ready(p, next, &ready, NULL) == LIE_OK && !ready);
        release(); prepared(p, r, next);
        consume_prepared(p, stage, &seq, next, 1, prefix[0], prefix[1]);
        assert(lie_qwen_preparation_release(p, next, NULL) == LIE_OK);
        assert(lie_qwen_preparation_progress(p, &outstanding, NULL) == LIE_OK && !outstanding);
        assert(lie_qwen_preparation_describe(p, &info) == LIE_OK &&
               info.submitted == 2 && info.consumed == 2 && info.read_calls == 2 &&
               !info.discarded && !info.tickets && info.prepared_bytes == 2 * DIM * sizeof(float));
        assert(lie_qwen_preparation_sequence_close(p, &seq, NULL) == LIE_OK);
    } else {
        lie_qwen_preparation_sequence old = seq;
        if (mode == 1) assert(lie_qwen_preparation_invalidate(p, &seq, true, NULL) == LIE_OK);
        else assert(lie_qwen_preparation_release(p, parent, NULL) == LIE_OK);
        assert(lie_qwen_preparation_sequence_close(p, &seq, NULL) == LIE_OK);
        assert(lie_qwen_preparation_submit(p, &old, 0, &h, 1, prefix, 1, &next, NULL) == LIE_INVALID);
        assert(lie_qwen_preparation_progress(p, &outstanding, NULL) == LIE_OK && outstanding == 1);
        assert(lie_qwen_preparation_describe(p, &info) == LIE_OK && !info.tickets && info.discarded == 2);
        if (mode == 3) atomic_store(&read_fault, 1);
        release(); lie_status rc = LIE_OK;
        for (unsigned n = 0; n < 30 && outstanding; ++n) {
            struct pollfd f = {lie_row_reader_fd(r), POLLIN, 0}; assert(poll(&f, 1, 1000) > 0);
            rc = lie_qwen_preparation_progress(p, &outstanding, NULL);
        }
        atomic_store(&read_fault, 0);
        assert(!outstanding && rc == (mode == 3 ? LIE_BACKEND_FAILED : LIE_OK));
        assert(lie_qwen_preparation_describe(p, &info) == LIE_OK && info.io_failures == (mode == 3));
    }
    assert(lie_qwen_preparation_sequence_close(p, &peer, NULL) == LIE_OK);
    lie_qwen_preparation_destroy(p); lie_row_stage_destroy(stage); lie_row_reader_destroy(r);
}
static void preparation_changed_chunk(int fd) {
    lie_row_reader_options ro = options(fd); ro.cache_bytes = 0; ro.requests = 3;
    lie_row_reader *r = open_reader(ro);
    lie_row_stage_options so; lie_row_stage_options_init(&so); so.reader = r;
    lie_row_stage *stage = NULL; assert(lie_row_stage_create(&so, &stage) == LIE_ROW_OK);
    lie_qwen_preparation_options o; lie_qwen_preparation_options_init(&o);
    o.reader = r; o.stage = stage; o.model = 92; o.context = 128;
    o.vocabulary = 512; o.max_chunk = 8;
    o.ngram.order = 2; o.ngram.heads_per_order = 1; o.ngram.eos_token = 99;
    o.ngram.multipliers[0] = 1; o.ngram.vocab[0] = 128;
    lie_qwen_preparation *p = NULL;
    assert(lie_qwen_preparation_create(&o, &p, NULL) == LIE_OK);
    lie_qwen_preparation_sequence seq = {0};
    assert(lie_qwen_preparation_sequence_open(p, &seq, NULL) == LIE_OK);
    lie_qwen_preparation_info info;
    assert(lie_qwen_preparation_describe(p, &info) == LIE_OK);
    size_t baseline_bytes = info.owned_bytes;
    int32_t h = -1, prefix[] = {7, 11, 12};
    uint64_t parent = 0, next = 0;
    assert(lie_qwen_preparation_submit(p, &seq, 0, &h, 1, prefix, 1,
                                       &parent, NULL) == LIE_OK);
    prepared(p, r, parent);
    assert(lie_qwen_preparation_lookahead(p, &seq, parent, prefix, 3, NULL) == LIE_OK);
    consume_prepared(p, stage, &seq, parent, 0, h, prefix[0]);
    assert(lie_qwen_preparation_release(p, parent, NULL) == LIE_OK);
    /* A shorter next chunk cannot inherit a two-token speculative row. The
     * owner invalidates that plan before submitting the changed frontier. */
    assert(lie_qwen_preparation_submit(p, &seq, 1, prefix, 1, prefix + 1, 1,
                                       &next, NULL) == LIE_INVALID && !next);
    assert(lie_qwen_preparation_invalidate(p, &seq, false, NULL) == LIE_OK);
    assert(lie_qwen_preparation_submit(p, &seq, 1, prefix, 1, prefix + 1, 1,
                                       &next, NULL) == LIE_OK);
    prepared(p, r, next);
    consume_prepared(p, stage, &seq, next, 1, prefix[0], prefix[1]);
    assert(lie_qwen_preparation_release(p, next, NULL) == LIE_OK);
    uint32_t outstanding = 0;
    /* Invalidation retires the logical ticket immediately, but an already
     * running speculative pread retains storage until its completion arrives.
     * Drain that owned work before asserting the final empty state. */
    for (unsigned attempt = 0; attempt < 5; ++attempt) {
        assert(lie_qwen_preparation_progress(p, &outstanding, NULL) == LIE_OK);
        if (!outstanding) break;
        struct pollfd ready = {lie_row_reader_fd(r), POLLIN, 0};
        assert(poll(&ready, 1, 1000) > 0);
    }
    assert(!outstanding);
    assert(lie_qwen_preparation_describe(p, &info) == LIE_OK);
    /* The discarded speculative plan can be cancelled before or after its
     * physical read. Its read-call count is not a deterministic oracle. */
    assert(info.submitted == 3 && info.consumed == 2 && info.discarded == 1 &&
           info.read_calls >= 2 && info.read_calls <= 4 &&
           !info.tickets && !info.io_outstanding &&
           info.owned_bytes == baseline_bytes);
    assert(lie_qwen_preparation_sequence_close(p, &seq, NULL) == LIE_OK);
    lie_qwen_preparation_destroy(p); lie_row_stage_destroy(stage); lie_row_reader_destroy(r);
}
static void staging_slices(int fd) {
    lie_row_reader_options opts = options(fd);
    opts.cache_bytes = 0;
    lie_row_reader *reader = open_reader(opts);
    lie_row_stage_options stage_opts;
    lie_row_stage_options_init(&stage_opts);
    stage_opts.reader = reader;
    lie_row_stage *stage = NULL;
    assert(lie_row_stage_create(&stage_opts, &stage) == LIE_ROW_OK);
    lie_row_stage_key key = {.model=2, .sequence=17, .generation=1, .revision=1,
                             .begin=4, .end=7};
    const uint32_t rows[] = {7, 31, 11};
    for (unsigned cancel = 0; cancel < 2; ++cancel) {
        lie_row_ticket ticket;
        assert(lie_row_stage_submit(stage, &key, rows, 3, &ticket) == LIE_ROW_OK);
        float output[2 * DIM] = {0};
        bool more = false;
        assert(lie_row_stage_copy_start(stage, ticket, &key, rows, 1, output,
                                       DIM) == LIE_ROW_STALE);
        assert(lie_row_stage_copy_start_next(stage, ticket, &key, rows + 1, 1,
                                            output, DIM, &more) == LIE_ROW_STALE && !more);
        assert(lie_row_stage_copy_start_next(stage, ticket, &key, rows, 1,
                                            output, DIM, &more) == LIE_ROW_OK && more);
        lie_row_completion completion;
        assert(lie_row_stage_copy_finish(stage, ticket, true, &completion) == LIE_ROW_OK);
        assert(completion.status == LIE_ROW_OK && completion.rows == 1 &&
               completion.elements == DIM && completion.tag == key.sequence);
        exact(rows, 1, output);
        lie_row_stage_info info;
        assert(lie_row_stage_describe(stage, &info) == LIE_ROW_OK);
        assert(info.active == 1 && info.ready == 1 && info.pending == 0 && !info.claimed);
        assert(info.submitted == cancel + 1 && info.consumed == cancel);
        lie_row_stage_view view;
        assert(lie_row_stage_claim(stage, ticket, &key, rows, 3, &view) == LIE_ROW_STALE);
        assert(lie_row_stage_copy_start_next(stage, ticket, &key, rows, 1, output,
                                            DIM, &more) == LIE_ROW_STALE && more);
        assert(lie_row_stage_copy_start_next(stage, ticket, &key, rows + 1, 2, output,
                                            2 * DIM, &more) == LIE_ROW_OK && !more);
        if (cancel) {
            assert(lie_row_stage_release(stage, ticket) == LIE_ROW_OK);
            assert(lie_row_stage_copy_finish(stage, ticket, true, &completion) == LIE_ROW_STALE);
            exact(rows, 1, output); // Release never writes the detached output.
        } else {
            assert(lie_row_stage_copy_finish(stage, ticket, false, &completion) == LIE_ROW_OK);
            assert(completion.status == LIE_ROW_OK && completion.rows == 2 &&
                   completion.elements == 2 * DIM);
            exact(rows + 1, 2, output);
        }
        assert(lie_row_stage_poll(stage, ticket, NULL) == LIE_ROW_STALE);
        assert(lie_row_stage_describe(stage, &info) == LIE_ROW_OK && !info.active &&
               !info.ready && info.submitted == cancel + 1 && info.consumed == 1 &&
               info.discarded == cancel && info.timed_reads == cancel + 1);
    }
    lie_row_stage_destroy(stage);
    lie_row_reader_destroy(reader);
}
static void preparation_async(int fd, unsigned mode) {
    lie_row_reader_options ro = options(fd); ro.cache_bytes = 0; ro.requests = 3;
    lie_row_reader *r = open_reader(ro);
    lie_row_stage_options so; lie_row_stage_options_init(&so); so.reader = r;
    lie_row_stage *stage = NULL; assert(lie_row_stage_create(&so, &stage) == LIE_ROW_OK);
    lie_qwen_preparation_options o; lie_qwen_preparation_options_init(&o);
    o.reader = r; o.stage = stage; o.model = 92; o.context = 128; o.vocabulary = 512; o.max_chunk = 8;
    o.ngram.order = 2; o.ngram.heads_per_order = 1; o.ngram.eos_token = 99;
    o.ngram.multipliers[0] = 1; o.ngram.vocab[0] = 128;
    lie_qwen_preparation *p = NULL;
    assert(lie_qwen_preparation_create(&o, &p, NULL) == LIE_OK);
    lie_qwen_preparation_sequence seq = {0};
    assert(lie_qwen_preparation_sequence_open(p, &seq, NULL) == LIE_OK);
    int32_t h = -1, prefix[] = {7, 11}; uint64_t parent = 0, child = 0;
    uint32_t row_id = 7, bad_row = 8, outstanding = 0;
    lie_row_stage_key key; lie_row_ticket row;
    float *output = malloc(DIM * sizeof(float)); assert(output);
    for (unsigned i = 0; i < DIM; ++i) output[i] = -123;
    arm(BASE + 7 * DIM * 2);
    assert(lie_qwen_preparation_submit(p, &seq, 0, &h, 1, prefix, 1, &parent, NULL) == LIE_OK);
    reached();
    assert(lie_qwen_preparation_select(p, &seq, 0, &h, 1, parent, &key, &row, NULL) == LIE_INVALID);
    assert(lie_qwen_preparation_select_async(p, &seq, 0, &h, 1, parent, &key, &row, NULL) == LIE_OK);
    assert(lie_qwen_preparation_mark_bound(p, &seq, parent, NULL) == LIE_OK);
    assert(lie_qwen_preparation_bound_ticket(p, seq.sequence) == parent);
    assert(lie_qwen_preparation_match(p, &seq, 0, &h, 1, prefix, 1, NULL) == LIE_OK);
    assert(lie_row_stage_copy_start(stage, row, &key, &bad_row, 1, output, DIM) == LIE_ROW_STALE);
    assert(lie_row_stage_copy_start(stage, row, &key, &row_id, 1, output, DIM) == LIE_ROW_OK);
    assert(lie_row_stage_copy_start(stage, row, &key, &row_id, 1, output, DIM) == LIE_ROW_STALE);
    lie_row_completion c = {.tag = 777};
    assert(lie_row_stage_copy_finish(stage, row, false, &c) == LIE_ROW_PENDING && c.tag == 777);
    assert(lie_qwen_preparation_lookahead(p, &seq, parent, prefix, 2, NULL) == LIE_OK);
    assert(seq.revision == 1 && !lie_qwen_preparation_has_lookahead(p, &seq));
    for (unsigned i = 0; i < DIM; ++i) assert(output[i] == -123);
    if (mode >= 2) {
        assert(lie_qwen_preparation_clear_bound(p, parent));
        assert(lie_qwen_preparation_invalidate(p, &seq, mode == 3, NULL) == LIE_OK);
        free(output); output = NULL; // Pending reader must never write a retired consumer.
    }
    if (mode == 1) atomic_store(&read_fault, 1);
    release();
    if (mode < 2) {
        assert(lie_row_stage_copy_finish(stage, row, true, &c) == LIE_ROW_OK);
        assert(c.status == (mode ? LIE_ROW_IO : LIE_ROW_OK));
        assert(c.rows == 1 && c.elements == DIM);
        assert(c.submitted_ns && c.ready_ns >= c.submitted_ns);
        if (!mode) {
            exact(&row_id, 1, output);
            assert(lie_qwen_preparation_confirm(p, &seq, 1, prefix, 1, NULL) == LIE_OK);
            assert(lie_qwen_preparation_bound_ticket(p, seq.sequence) == parent);
            assert(lie_qwen_preparation_clear_bound(p, parent));
            assert(lie_qwen_preparation_release(p, parent, NULL) == LIE_OK);
            assert(lie_qwen_preparation_has_lookahead(p, &seq));
            assert(lie_qwen_preparation_submit(p, &seq, 1, prefix, 1, prefix + 1, 1, &child, NULL) == LIE_OK);
            prepared(p, r, child);
            consume_prepared(p, stage, &seq, child, 1, prefix[0], prefix[1]);
            assert(lie_qwen_preparation_release(p, child, NULL) == LIE_OK);
            lie_qwen_preparation_info info;
            assert(lie_qwen_preparation_describe(p, &info) == LIE_OK &&
                info.submitted == 2 && info.consumed == 2 && info.read_calls == 2 &&
                info.timed_reads == 2 && info.timing_valid && !info.tickets);
        } else {
            for (unsigned i = 0; i < DIM; ++i) assert(output[i] == -123);
            assert(lie_qwen_preparation_clear_bound(p, parent));
            (void)lie_qwen_preparation_invalidate(p, &seq, false, NULL);
        }
        assert(lie_row_stage_copy_finish(stage, row, false, &c) == LIE_ROW_STALE);
    }
    do {
        (void)lie_qwen_preparation_progress(p, &outstanding, NULL);
        if (outstanding) { struct pollfd f = {lie_row_reader_fd(r), POLLIN, 0}; assert(poll(&f, 1, 1000) > 0); }
    } while (outstanding);
    atomic_store(&read_fault, 0);
    free(output);
    assert(lie_qwen_preparation_sequence_close(p, &seq, NULL) == LIE_OK);
    lie_qwen_preparation_destroy(p); lie_row_stage_destroy(stage); lie_row_reader_destroy(r);
}
static void random_access_advice(int fd) {
    const int errors[] = {0, ENOSYS, EINVAL};
    advice_source = fd;
    for (unsigned i = 0; i < sizeof(errors) / sizeof(*errors); ++i) {
        advice_error = errors[i];
        unsigned before = advice_calls;
        int flags = fcntl(fd, F_GETFL);
        off_t position = lseek(fd, 0, SEEK_CUR);
        lie_row_reader *r = open_reader(options(fd));
        assert(advice_calls - before == (unsigned)LIE_ROW_RANDOM_ACCESS);
        assert(fcntl(fd, F_GETFL) == flags && lseek(fd, 0, SEEK_CUR) == position);
        uint32_t ids[] = {31, 1, 31, 4031};
        float output[4 * DIM];
        lie_row_ticket ticket;
        assert(lie_row_reader_submit(r, ids, 4, output, 4 * DIM, LIE_ROW_DEMAND,
                                     17, &ticket) == LIE_ROW_OK);
        lie_row_completion completion = wait_for(r, ticket);
        assert(completion.status == LIE_ROW_OK && completion.tag == 17);
        exact(ids, 4, output);
        lie_row_reader_destroy(r);
    }
    advice_source = -1;
    advice_error = 0;
}
int main(void) {
    int fd = file();
    random_access_advice(fd);
    gathers(fd);
    pending_cancel(fd);
    priority_and_failures(fd);
    allocation_failures(fd);
    close_pending(fd);
    direct_tail(fd);
    stage_owner_resume_timing(fd);
    staging(fd);
    staging_slices(fd);
    preparation(fd);
    for (unsigned mode = 0; mode < 4; ++mode) preparation_lookahead(fd, mode);
    preparation_changed_chunk(fd);
    for (unsigned mode = 0; mode < 4; ++mode) preparation_async(fd, mode);
    close(fd);
    assert(atomic_load(&created) == atomic_load(&joined));
    puts("C17 row reader: bounded async tickets, priority, cancellation, faults, stale generations "
         "and retirement PASS; HOST NOT-INFERENCE");
}
