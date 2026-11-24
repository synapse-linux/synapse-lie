/* SPDX-License-Identifier: MIT */
/* Link-only reader diagnostic. No payload faults, cache advice, I/O policy or
 * arithmetic changes. Residency observations are racy snapshots, not a claim
 * about physical device bytes. A single large request is permitted at a time. */
#define _GNU_SOURCE 1
#include "lie/row_reader.h"
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

enum { CAPACITY = 131072 };
typedef struct {
    uint64_t begin, end, cpu_ns, requested, offset;
    int64_t returned;
    uint64_t input_blocks, voluntary, involuntary;
    uint64_t before_begin, before_end, after_begin, after_end;
    uint32_t tid, pages, before_mask, after_mask, valid;
    int32_t saved_errno;
} record;
typedef struct {
    uint64_t magic, record_bytes, count, sequence, submitted_ns, ready_ns;
    uint64_t instance, generation, rows, elements;
    uint32_t slot, valid;
} frame;
_Static_assert(sizeof(record) == 128 && sizeof(frame) == 88, "Probe wire layout");
static record records[CAPACITY];
static _Atomic bool active, poisoned;
static _Atomic unsigned count, completed, inflight;
static uint64_t sequence;
static int output_fd = -1;
static struct {
    lie_row_reader *owner;
    void *address;
    uint64_t offset, bytes, map_offset;
    size_t map_bytes, page_bytes;
    dev_t device;
    ino_t inode;
    bool enabled;
} mapping;
static _Thread_local int checked_fd = -1;

static uint64_t stamp(clockid_t clock) {
    struct timespec t;
    if (clock_gettime(clock, &t) || t.tv_sec < 0 || t.tv_nsec < 0 ||
        t.tv_nsec >= 1000000000 || (uint64_t)t.tv_sec >
        (UINT64_MAX - (uint64_t)t.tv_nsec) / 1000000000) return 0;
    return (uint64_t)t.tv_sec * 1000000000 + (uint64_t)t.tv_nsec;
}
static bool enabled(void) {
    const char *p = getenv("LIE_DIAG_ROW_SERVICE_EVENTS");
    return p && *p;
}
lie_row_status __real_lie_row_reader_create(const lie_row_reader_options *, lie_row_reader **);
lie_row_status __wrap_lie_row_reader_create(const lie_row_reader_options *o, lie_row_reader **out) {
    lie_row_status rc = __real_lie_row_reader_create(o, out);
    int saved = errno;
    if (rc != LIE_ROW_OK || !enabled() || o->encoding != LIE_WEIGHT_ENCODING_BF16 ||
        o->elements != 160) { errno = saved; return rc; }
    bool valid = !mapping.owner;
    struct stat st;
    long page = sysconf(_SC_PAGESIZE);
    valid = valid && page == 4096 && o->rows <= UINT64_MAX / 320 &&
            !fstat(o->descriptor, &st) && st.st_uid == geteuid();
    /* Owning the file is required: kernels can return conservative residency
     * information to unprivileged nonowners. We do not bypass that restriction. */
    if (valid) {
        mapping.owner = *out;
        mapping.enabled = true;
        mapping.offset = o->offset;
        mapping.bytes = o->rows * 320;
        mapping.map_offset = o->offset & ~UINT64_C(4095);
        mapping.page_bytes = (size_t)page;
        uint64_t bytes = o->offset - mapping.map_offset + mapping.bytes;
        valid = bytes <= SIZE_MAX - 4095;
        if (valid) {
            mapping.map_bytes = (size_t)((bytes + 4095) & ~UINT64_C(4095));
            mapping.address = mmap(NULL, mapping.map_bytes, PROT_NONE, MAP_SHARED,
                                   o->descriptor, (off_t)mapping.map_offset);
            valid = mapping.address != MAP_FAILED;
            if (!valid) mapping.address = NULL;
        }
        mapping.device = st.st_dev;
        mapping.inode = st.st_ino;
    }
    if (!valid) atomic_store(&poisoned, true);
    fprintf(stderr, "{\"row_residency_bind\":true,\"valid\":%s,\"page_bytes\":%zu,"
        "\"offset\":%" PRIu64 ",\"bytes\":%" PRIu64 ",\"map_offset\":%" PRIu64
        ",\"map_bytes\":%zu,\"file_owned_by_process_user\":%s,\"payload_touched\":false}\n",
        valid ? "true" : "false", mapping.page_bytes, mapping.offset, mapping.bytes,
        mapping.map_offset, mapping.map_bytes, valid ? "true" : "false");
    errno = saved;
    return rc;
}
lie_row_status __real_lie_row_reader_close(lie_row_reader **, int *);
lie_row_status __wrap_lie_row_reader_close(lie_row_reader **owner, int *error) {
    bool tracked = owner && *owner && *owner == mapping.owner;
    lie_row_status rc = __real_lie_row_reader_close(owner, error);
    int saved = errno;
    if (tracked && !*owner) {
        bool valid = !atomic_load(&active) && !atomic_load(&inflight);
        if (mapping.address && munmap(mapping.address, mapping.map_bytes)) valid = false;
        if (!valid) atomic_store(&poisoned, true);
        fprintf(stderr, "{\"row_residency_close\":true,\"valid\":%s,\"frames\":%" PRIu64 "}\n",
                valid && !atomic_load(&poisoned) ? "true" : "false", sequence);
        mapping.owner = NULL;
        mapping.address = NULL;
        mapping.enabled = false;
    }
    errno = saved;
    return rc;
}
bool lie_row_service_begin(void) {
    if (!enabled()) return false;
    bool expected = false;
    if (!mapping.enabled || !mapping.address || atomic_load(&poisoned) ||
        atomic_load(&inflight) || !atomic_compare_exchange_strong(&active, &expected, true)) {
        atomic_store(&poisoned, true);
        return false;
    }
    atomic_store(&count, 0);
    atomic_store(&completed, 0);
    return true;
}
void lie_row_service_abort(void) {
    atomic_store(&active, false);
    atomic_store(&poisoned, true);
}
static bool enter(unsigned *slot) {
    atomic_fetch_add(&inflight, 1);
    if (!atomic_load(&active)) {
        atomic_fetch_sub(&inflight, 1);
        return false;
    }
    *slot = atomic_fetch_add(&count, 1);
    return true;
}
static uint64_t delta(long a, long b, bool *valid) {
    if (a < 0 || b < a) { *valid = false; return 0; }
    return (uint64_t)(b - a);
}
static bool sample(int fd, off_t at, size_t n, uint32_t *pages, uint32_t *mask) {
    if (!mapping.address || at < 0 || (uint64_t)at < mapping.offset || !n || n > 320 ||
        (uint64_t)at - mapping.offset > mapping.bytes ||
        n > mapping.bytes - ((uint64_t)at - mapping.offset)) return false;
    if (checked_fd != fd) {
        struct stat st;
        if (fstat(fd, &st) || st.st_dev != mapping.device || st.st_ino != mapping.inode)
            return false;
        checked_fd = fd; /* Reader descriptor lifetime ends only after its workers join. */
    }
    uint64_t base = (uint64_t)at & ~UINT64_C(4095);
    *pages = (uint32_t)(((uint64_t)at - base + n + 4095) / 4096);
    if (!*pages || *pages > 2) return false;
    unsigned char vec[2] = {0, 0};
    if (mincore((unsigned char *)mapping.address + (size_t)(base - mapping.map_offset),
                (size_t)*pages * 4096, vec)) return false;
    *mask = 0;
    for (unsigned i = 0; i < *pages; ++i) *mask |= (uint32_t)(vec[i] & 1u) << i;
    return true;
}
ssize_t __real_pread(int, void *, size_t, off_t);
ssize_t __wrap_pread(int fd, void *p, size_t n, off_t at) {
    unsigned slot;
    int entry_errno = errno;
    if (!enter(&slot)) { errno = entry_errno; return __real_pread(fd, p, n, at); }
    record r = {.requested = n, .offset = (uint64_t)at};
    r.before_begin = stamp(CLOCK_MONOTONIC);
    bool valid = sample(fd, at, n, &r.pages, &r.before_mask);
    r.before_end = stamp(CLOCK_MONOTONIC);
    struct rusage before = {0}, after = {0};
    bool usage = !getrusage(RUSAGE_THREAD, &before);
    uint64_t cpu = stamp(CLOCK_THREAD_CPUTIME_ID);
    r.begin = stamp(CLOCK_MONOTONIC);
    errno = entry_errno;
    ssize_t rc = __real_pread(fd, p, n, at);
    r.saved_errno = errno;
    r.end = stamp(CLOCK_MONOTONIC);
    uint64_t cpu_end = stamp(CLOCK_THREAD_CPUTIME_ID);
    usage = !getrusage(RUSAGE_THREAD, &after) && usage;
    r.after_begin = stamp(CLOCK_MONOTONIC);
    uint32_t pages = 0;
    bool after_ok = sample(fd, at, n, &pages, &r.after_mask);
    r.after_end = stamp(CLOCK_MONOTONIC);
    valid = valid && after_ok && r.pages == pages && usage && cpu && cpu_end >= cpu &&
            r.before_begin && r.before_begin <= r.before_end && r.before_end <= r.begin &&
            r.begin <= r.end && r.end <= r.after_begin && r.after_begin <= r.after_end;
    r.cpu_ns = cpu_end >= cpu ? cpu_end - cpu : 0;
    r.returned = rc;
    r.input_blocks = delta(before.ru_inblock, after.ru_inblock, &valid);
    r.voluntary = delta(before.ru_nvcsw, after.ru_nvcsw, &valid);
    r.involuntary = delta(before.ru_nivcsw, after.ru_nivcsw, &valid);
    r.tid = (uint32_t)syscall(SYS_gettid);
    r.valid = valid;
    if (slot < CAPACITY) records[slot] = r;
    else valid = false;
    if (!valid) atomic_store(&poisoned, true);
    atomic_fetch_add_explicit(&completed, 1, memory_order_release);
    atomic_fetch_sub(&inflight, 1);
    errno = r.saved_errno;
    return rc;
}
static int by_begin(const void *a, const void *b) {
    const record *x = a, *y = b;
    return (x->begin > y->begin) - (x->begin < y->begin);
}
static bool write_all(const void *p, size_t n) {
    const unsigned char *s = p;
    while (n) {
        ssize_t k = write(output_fd, s, n);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0 || (size_t)k > n) return false;
        s += (size_t)k;
        n -= (size_t)k;
    }
    return true;
}
static void close_output(void) { if (output_fd >= 0) (void)close(output_fd); }
void lie_row_service_end(lie_row_ticket t, const lie_row_completion *c) {
    if (!c || c->rows < 512 || !atomic_exchange(&active, false)) return;
    unsigned n = atomic_load(&count);
    bool valid = !atomic_load(&poisoned) && !atomic_load(&inflight) && n <= CAPACITY &&
                 n == atomic_load_explicit(&completed, memory_order_acquire);
    uint64_t resident = 0, partial = 0, absent = 0, errors = 0;
    if (valid) {
        qsort(records, n, sizeof(*records), by_begin);
        for (unsigned i = 0; i < n; ++i) {
            record *e = records + i;
            if (!e->valid || e->before_begin < c->submitted_ns || e->after_end > c->ready_ns)
                valid = false;
            resident += e->before_mask == (1u << e->pages) - 1;
            absent += e->before_mask == 0;
            partial += e->before_mask && e->before_mask != (1u << e->pages) - 1;
            errors += e->returned <= 0;
        }
        if (output_fd < 0) {
            output_fd = open(getenv("LIE_DIAG_ROW_SERVICE_EVENTS"),
                             O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
            if (output_fd < 0 || atexit(close_output)) valid = false;
        }
    }
    frame f = {.magic = UINT64_C(0x003131325252494c), .record_bytes = sizeof(record),
        .count = n, .sequence = ++sequence, .submitted_ns = c->submitted_ns,
        .ready_ns = c->ready_ns, .instance = t.instance, .generation = t.generation,
        .rows = c->rows, .elements = c->elements, .slot = t.slot, .valid = valid};
    if (valid && (!write_all(&f, sizeof(f)) || !write_all(records, n * sizeof(*records))))
        valid = false;
    if (!valid) atomic_store(&poisoned, true);
    fprintf(stderr, "{\"row_residency_probe\":true,\"sequence\":%" PRIu64
        ",\"valid\":%s,\"records\":%u,\"resident_before\":%" PRIu64
        ",\"partial_before\":%" PRIu64 ",\"absent_before\":%" PRIu64
        ",\"errors_or_EOF\":%" PRIu64 "}\n",
        sequence, valid ? "true" : "false", n, resident, partial, absent, errors);
}
