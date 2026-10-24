/* SPDX-License-Identifier: MIT */
/* Link-only C1 diagnostic. One large reader request at a time; overlap poisons
 * qualification rather than resetting live records. No I/O or numeric policy. */
#define _GNU_SOURCE 1
#include "lie/row_reader.h"
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

enum { CAPACITY = 131072, READ_CALL = 0, DECODE_CALL = 1 };
typedef struct {
    uint64_t begin, end, cpu_ns, requested;
    int64_t returned;
    uint32_t tid, kind;
    int32_t status, saved_errno;
    uint64_t input_blocks, voluntary, involuntary;
    int64_t offset;
    int32_t fd, enter_cpu, exit_cpu, reserved;
} record;
typedef struct {
    uint64_t magic, record_bytes, count, sequence, submitted_ns, ready_ns;
    uint64_t instance, generation, rows, elements;
    uint32_t slot, valid;
} frame;
_Static_assert(sizeof(record) == 104 && sizeof(frame) == 88, "Probe wire layout v2");
static record records[CAPACITY];
static _Atomic bool active, poisoned;
static _Atomic unsigned count, completed, inflight;
static uint64_t sequence;
static int output_fd = -1;

static uint64_t stamp(clockid_t clock) {
    struct timespec t;
    if (clock_gettime(clock, &t) || t.tv_sec < 0 || t.tv_nsec < 0 ||
        t.tv_nsec >= 1000000000 || (uint64_t)t.tv_sec >
        (UINT64_MAX - (uint64_t)t.tv_nsec) / 1000000000) return 0;
    return (uint64_t)t.tv_sec * 1000000000 + (uint64_t)t.tv_nsec;
}
bool lie_row_service_begin(void) {
    bool expected = false;
    if (atomic_load(&poisoned) || atomic_load(&inflight) ||
        !atomic_compare_exchange_strong(&active, &expected, true)) {
        atomic_store(&poisoned, true);
        return false;
    }
    atomic_store(&count, 0);
    atomic_store(&completed, 0);
    return true; /* Called before the original submit can wake reader workers. */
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
static void finish_call(unsigned slot, record r, uint64_t cpu_start,
                        const struct rusage *before, bool usage_ok) {
    struct rusage after = {0};
    uint64_t cpu_end = stamp(CLOCK_THREAD_CPUTIME_ID);
    bool valid = usage_ok && !getrusage(RUSAGE_THREAD, &after) && r.begin &&
                 r.end >= r.begin && cpu_start && cpu_end >= cpu_start &&
                 r.enter_cpu >= 0 && r.exit_cpu >= 0;
    r.cpu_ns = cpu_end >= cpu_start ? cpu_end - cpu_start : 0;
    r.input_blocks = delta(before->ru_inblock, after.ru_inblock, &valid);
    r.voluntary = delta(before->ru_nvcsw, after.ru_nvcsw, &valid);
    r.involuntary = delta(before->ru_nivcsw, after.ru_nivcsw, &valid);
    r.tid = (uint32_t)syscall(SYS_gettid);
    if (slot < CAPACITY) records[slot] = r;
    else valid = false;
    if (!valid) atomic_store(&poisoned, true);
    atomic_fetch_add_explicit(&completed, 1, memory_order_release);
    atomic_fetch_sub(&inflight, 1);
}
ssize_t __real_pread(int, void *, size_t, off_t);
ssize_t __wrap_pread(int fd, void *p, size_t n, off_t at) {
    unsigned slot;
    int entry_errno = errno;
    if (!enter(&slot)) { errno = entry_errno; return __real_pread(fd, p, n, at); }
    struct rusage before = {0};
    bool ok = !getrusage(RUSAGE_THREAD, &before);
    int enter_cpu = sched_getcpu();
    uint64_t cpu = stamp(CLOCK_THREAD_CPUTIME_ID), a = stamp(CLOCK_MONOTONIC);
    errno = entry_errno;
    ssize_t rc = __real_pread(fd, p, n, at);
    int saved = errno;
    uint64_t b = stamp(CLOCK_MONOTONIC);
    int exit_cpu = sched_getcpu();
    finish_call(slot, (record){.begin=a,.end=b,.requested=n,.returned=rc,
                .kind=READ_CALL,.status=rc < 0 ? -1 : 0,.saved_errno=saved,
                .fd=fd,.offset=at,.enter_cpu=enter_cpu,.exit_cpu=exit_cpu},
                cpu, &before, ok);
    errno = saved;
    return rc;
}
lie_weight_status __real_lie_weight_decode_f32(lie_weight_encoding,const void *,
    size_t,size_t,float *,size_t);
lie_weight_status __wrap_lie_weight_decode_f32(lie_weight_encoding encoding,
    const void *p,size_t bytes,size_t elements,float *out,size_t capacity) {
    unsigned slot;
    int entry_errno = errno;
    if (encoding != LIE_WEIGHT_ENCODING_BF16 || elements != 160 || !enter(&slot)) {
        errno = entry_errno;
        return __real_lie_weight_decode_f32(encoding,p,bytes,elements,out,capacity);
    }
    struct rusage before = {0};
    bool ok = !getrusage(RUSAGE_THREAD, &before);
    int enter_cpu = sched_getcpu();
    uint64_t cpu = stamp(CLOCK_THREAD_CPUTIME_ID), a = stamp(CLOCK_MONOTONIC);
    errno = entry_errno;
    lie_weight_status rc = __real_lie_weight_decode_f32(encoding,p,bytes,elements,out,capacity);
    int saved = errno;
    uint64_t b = stamp(CLOCK_MONOTONIC);
    int exit_cpu = sched_getcpu();
    finish_call(slot, (record){.begin=a,.end=b,.requested=bytes,.returned=(int64_t)elements,
                .kind=DECODE_CALL,.status=(int32_t)rc,.saved_errno=saved,
                .fd=-1,.offset=-1,.enter_cpu=enter_cpu,.exit_cpu=exit_cpu},
                cpu, &before, ok);
    errno = saved;
    return rc;
}
static int by_begin(const void *a,const void *b) {
    const record *x=a,*y=b;
    return (x->begin>y->begin)-(x->begin<y->begin);
}
static bool write_all(const void *p,size_t n) {
    const unsigned char *s=p;
    while (n) {
        ssize_t k=write(output_fd,s,n);
        if (k<0 && errno==EINTR) continue;
        if (k<=0 || (size_t)k>n) return false;
        s+=(size_t)k;n-=(size_t)k;
    }
    return true;
}
static void close_output(void) { if (output_fd>=0) (void)close(output_fd); }
void lie_row_service_end(lie_row_ticket t,const lie_row_completion *c) {
    if (!c || c->rows<512 || !atomic_exchange(&active,false)) return;
    unsigned n=atomic_load(&count);
    bool valid=!atomic_load(&poisoned) && !atomic_load(&inflight) &&
               n<=CAPACITY && n==atomic_load_explicit(&completed,memory_order_acquire);
    uint64_t reads=0,decodes=0,errors=0;
    if (valid) {
        qsort(records,n,sizeof(*records),by_begin);
        for (unsigned i=0;i<n;++i) {
            record *e=records+i;
            if (!e->begin || e->end<e->begin || e->kind>DECODE_CALL) valid=false;
            reads+=e->kind==READ_CALL;decodes+=e->kind==DECODE_CALL;errors+=e->status!=0;
        }
        if (output_fd<0) {
            const char *path=getenv("LIE_DIAG_ROW_SERVICE_EVENTS");
            if (path && *path) output_fd=open(path,O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);
            if (output_fd<0 || atexit(close_output)) valid=false;
        }
    }
    frame f={.magic=UINT64_C(0x323043565352494c),.record_bytes=sizeof(record),
        .count=n,.sequence=++sequence,.submitted_ns=c->submitted_ns,.ready_ns=c->ready_ns,
        .instance=t.instance,.generation=t.generation,.rows=c->rows,.elements=c->elements,
        .slot=t.slot,.valid=valid};
    if (valid && (!write_all(&f,sizeof(f)) || !write_all(records,n*sizeof(*records)))) valid=false;
    fprintf(stderr,"{\"row_service_probe\":true,\"sequence\":%" PRIu64
        ",\"valid\":%s,\"records\":%u,\"reads\":%" PRIu64
        ",\"decodes\":%" PRIu64 ",\"errors\":%" PRIu64 "}\n",
        sequence,valid?"true":"false",n,reads,decodes,errors);
}
