/* SPDX-License-Identifier: MIT */
/* Private C17 phase observer. No kernel, HIP synchronization, I/O policy,
 * worker, numerical conversion or inference algorithm is added here. */
#define _GNU_SOURCE
#include "prefill-boundary-probe.h"
#include "lie/qwen_preparation.h"
#include <rocprofiler-sdk-roctx/roctx.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#ifndef LIE_DIAG_PREFILL_BOUNDARY_CAPACITY
#define LIE_DIAG_PREFILL_BOUNDARY_CAPACITY 4096u
#endif
enum { PREPARE = 1, EXECUTOR = 2, PHASE = 3 };
typedef struct {
    uint64_t begin, end, range;
    uint32_t context, rows, thread, kind;
    int status;
    bool selected;
    atomic_bool complete;
} record;
typedef struct {
    bool active, selected;
    uint32_t context, rows;
    uint64_t begin, range;
    char label[80];
} phase;
static record records[LIE_DIAG_PREFILL_BOUNDARY_CAPACITY];
static atomic_bool enabled, invalid, tracing;
static atomic_uint count, phase_owner;
static _Thread_local phase current;

static unsigned thread(void) { return (unsigned)syscall(SYS_gettid); }
static uint64_t now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) || t.tv_sec < 0 || t.tv_nsec < 0 ||
        t.tv_nsec >= 1000000000 || (uint64_t)t.tv_sec >
        (UINT64_MAX - (uint64_t)t.tv_nsec) / UINT64_C(1000000000)) {
        atomic_store(&invalid, true); return 0;
    }
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}
static bool selected(uint32_t n) {
    static const uint32_t frontiers[] = {
        2048, 8192, 65536, 131072, 196608, 229376, 249856, 262144
    };
    for (size_t i = 0; i < sizeof(frontiers) / sizeof(*frontiers); ++i)
        if (frontiers[i] == n) return true;
    return false;
}
static void profiler(bool resume) {
    /* The frozen command uses rocprofv3 --selected-regions, initially stopped.
     * Issue only actual edges; an unselected phase or finalization must not
     * repeatedly stop an already stopped context. */
    if (atomic_load_explicit(&tracing, memory_order_relaxed) == resume) return;
    int saved = errno;
    int rc = resume ? roctxProfilerResume(0) : roctxProfilerPause(0);
    if (rc) atomic_store(&invalid, true);
    else atomic_store_explicit(&tracing, resume, memory_order_relaxed);
    errno = saved;
}
static void emit(unsigned kind, uint64_t a, uint64_t b, int status) {
    unsigned slot = atomic_fetch_add(&count, 1);
    if (slot >= LIE_DIAG_PREFILL_BOUNDARY_CAPACITY) {
        atomic_store(&invalid, true); return;
    }
    record *r = records + slot;
    atomic_store_explicit(&r->complete, false, memory_order_relaxed);
    r->begin = a; r->end = b; r->range = current.range;
    r->context = current.context; r->rows = current.rows;
    r->thread = thread(); r->kind = kind; r->status = status;
    r->selected = current.selected;
    if (!a || b < a) atomic_store(&invalid, true);
    atomic_store_explicit(&r->complete, true, memory_order_release);
}
static bool begin(uint32_t frontier, size_t rows) {
    unsigned owner = 0;
    if (current.active || !atomic_compare_exchange_strong(&phase_owner, &owner, thread())) {
        atomic_store(&invalid, true); return false;
    }
    current = (phase){.active = true, .context = frontier,
                      .rows = (uint32_t)rows, .selected = selected(frontier)};
    if (rows != 2048) atomic_store(&invalid, true);
    /* Initialization may be recorded before the first selected frontier.
     * Thereafter only these explicit preparation+prefill regions are active;
     * decode, first-token sampling and checkpoint serialization stay paused. */
    profiler(current.selected);
    if (current.selected) {
        int saved = errno;
        snprintf(current.label, sizeof(current.label), "lie.prefill.prepared/%u", frontier);
        current.range = roctxRangeStartA(current.label);
        errno = saved;
    }
    current.begin = now();
    return true;
}
static void end(int status) {
    emit(PHASE, current.begin, now(), status);
    if (current.selected) {
        int saved = errno;
        roctxRangeStop(current.range);
        errno = saved;
    }
    profiler(false);
    current = (phase){0};
    atomic_store(&phase_owner, 0);
}

lie_status __real_lie_qwen_preparation_submit(lie_qwen_preparation *,
    const lie_qwen_preparation_sequence *, uint32_t, const int32_t *, size_t,
    const int32_t *, size_t, uint64_t *, lie_error *);
lie_status __wrap_lie_qwen_preparation_submit(lie_qwen_preparation *p,
    const lie_qwen_preparation_sequence *s, uint32_t first, const int32_t *history,
    size_t history_count, const int32_t *tokens, size_t rows, uint64_t *ticket,
    lie_error *error) {
    if (!atomic_load_explicit(&enabled, memory_order_relaxed))
        return __real_lie_qwen_preparation_submit(p, s, first, history, history_count,
                                                 tokens, rows, ticket, error);
    int entry = errno;
    bool observed = false;
    if (rows <= UINT32_MAX - first) observed = begin(first + (uint32_t)rows, rows);
    else atomic_store(&invalid, true);
    uint64_t a = observed ? now() : 0;
    errno = entry;
    lie_status rc = __real_lie_qwen_preparation_submit(p, s, first, history,
                                      history_count, tokens, rows, ticket, error);
    int saved = errno;
    if (observed) {
        emit(PREPARE, a, now(), rc);
        if (rc != LIE_OK || !ticket || !*ticket) {
            if (rc == LIE_OK) atomic_store(&invalid, true);
            end(rc);
        }
    }
    errno = saved;
    return rc;
}
lie_status __real_lie_sequence_prefill(lie_sequence *, const int32_t *, size_t, lie_error *);
lie_status __wrap_lie_sequence_prefill(lie_sequence *s, const int32_t *tokens,
                                      size_t count_tokens, lie_error *error) {
    if (!atomic_load_explicit(&enabled, memory_order_relaxed))
        return __real_lie_sequence_prefill(s, tokens, count_tokens, error);
    int entry = errno;
    bool observed = current.active && atomic_load(&phase_owner) == thread();
    if (!observed || count_tokens != current.context) atomic_store(&invalid, true);
    uint64_t a = observed ? now() : 0;
    errno = entry;
    lie_status rc = __real_lie_sequence_prefill(s, tokens, count_tokens, error);
    int saved = errno;
    if (observed) { emit(EXECUTOR, a, now(), rc); end(rc); }
    errno = saved;
    return rc;
}

int lie_diag_prefill_run(int argc, char **argv, int (*client_main)(int, char **)) {
    if (!client_main) return 1;
    const char *path = getenv("LIE_DIAG_PREFILL_BOUNDARIES");
    if (!path || !*path) return client_main(argc, argv);
    if (path[0] != '/' || strnlen(path, 4096) >= 4096)
        return 1;
    bool inactive = false;
    if (!atomic_compare_exchange_strong(&enabled, &inactive, true)) return 1;
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) { atomic_store(&enabled, false); return 1; }
    FILE *out = fdopen(fd, "w");
    if (!out) { close(fd); atomic_store(&enabled, false); return 1; }
    atomic_store(&count, 0); atomic_store(&invalid, false); atomic_store(&phase_owner, 0);
    atomic_store(&tracing, false);
    current = (phase){0};
    int actual = client_main(argc, argv);
    int saved = errno;
    bool complete = atomic_load(&phase_owner) == 0;
    if (!complete) atomic_store(&invalid, true);
    atomic_store(&enabled, false);
    profiler(false);
    unsigned total = atomic_load(&count), kept = total;
    if (kept > LIE_DIAG_PREFILL_BOUNDARY_CAPACITY) kept = LIE_DIAG_PREFILL_BOUNDARY_CAPACITY;
    bool good = complete && !atomic_load(&invalid) && total == kept;
    if (fprintf(out, "{\"event\":\"identity\",\"schema\":\"synapse-lie.prefill-boundary.v1\","
        "\"actual_main_exit\":%d,\"records\":%u,\"overflow\":%u,"
        "\"performance_assessed\":false}\n", actual, kept, total - kept) < 0) good = false;
    for (unsigned i = 0; i < kept; ++i) {
        record *r = records + i;
        if (!atomic_load_explicit(&r->complete, memory_order_acquire)) { good = false; continue; }
        if (fprintf(out, "{\"event\":\"boundary\",\"kind\":%u,\"context\":%u,"
            "\"rows\":%u,\"thread\":%u,\"selected\":%s,\"range_id\":%"PRIu64","
            "\"begin_ns\":%"PRIu64",\"end_ns\":%"PRIu64",\"actual_result\":%d}\n",
            r->kind, r->context, r->rows, r->thread, r->selected ? "true" : "false",
            r->range, r->begin, r->end, r->status) < 0) good = false;
    }
    if (fprintf(out, "{\"event\":\"complete\",\"passed\":%s}\n", good ? "true" : "false") < 0)
        good = false;
    if (fclose(out)) good = false;
    errno = saved;
    return actual ? actual : good ? 0 : 1;
}
