/* SPDX-License-Identifier: MIT */
/* Link-only synchronous owner probe. Record outer calls only. Formatting
 * happens after the benchmark returns and all workers have joined. */
#include <hip/hip_runtime_api.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { ROW_WAIT, STREAM_SYNC, EVENT_SYNC, GRAPH_LAUNCH, COPY_ASYNC, DEVICE_SYNC, CATEGORIES };
typedef struct { uint64_t count, ns, longest_ns; } tally;
typedef struct {
    uint64_t start, finish, cpu;
    size_t width;
    tally calls[CATEGORIES];
} decode;

/* The qualification command has one synchronous dispatch owner. HIP
 * calls on other threads must never be charged to that owner. */
static decode samples[128];
static size_t used;
static _Thread_local decode *current;
static _Thread_local unsigned depth;

static uint64_t now(clockid_t clock) {
    struct timespec ts;
    if (clock_gettime(clock, &ts)) abort();
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

void g01_decode_start(size_t width) {
    if (current || depth || used >= sizeof(samples)/sizeof(samples[0]) ||
        !width || width > 8) abort();
    current = &samples[used++];
    current->width = width;
    current->start = now(CLOCK_MONOTONIC);
    current->cpu = now(CLOCK_THREAD_CPUTIME_ID);
}

void g01_decode_end(void) {
    if (!current || depth) abort();
    current->cpu = now(CLOCK_THREAD_CPUTIME_ID) - current->cpu;
    current->finish = now(CLOCK_MONOTONIC);
    current = NULL;
}

static uint64_t enter(void) {
    return current && ++depth == 1 ? now(CLOCK_MONOTONIC) : 0;
}

static void leave(unsigned kind, uint64_t start) {
    if (!current || --depth) return;
    const uint64_t delta = now(CLOCK_MONOTONIC) - start;
    tally *t = &current->calls[kind];
    t->count++;
    t->ns += delta;
    if (t->longest_ns < delta) t->longest_ns = delta;
}

uint64_t g01_reader_begin(void) { return enter(); }
void g01_reader_end(uint64_t start) { leave(ROW_WAIT, start); }

#define TRACE_HIP(function, kind, signature, args) \
    hipError_t __real_##function signature; \
    hipError_t __wrap_##function signature { \
        const uint64_t start = enter(); \
        hipError_t result = __real_##function args; \
        leave(kind, start); \
        return result; \
    }

TRACE_HIP(hipStreamSynchronize, STREAM_SYNC, (hipStream_t stream), (stream))
TRACE_HIP(hipEventSynchronize, EVENT_SYNC, (hipEvent_t event), (event))
TRACE_HIP(hipGraphLaunch, GRAPH_LAUNCH, (hipGraphExec_t graph, hipStream_t stream), (graph, stream))
TRACE_HIP(hipMemcpyAsync, COPY_ASYNC,
          (void *dst, const void *src, size_t n, hipMemcpyKind kind, hipStream_t stream),
          (dst, src, n, kind, stream))
TRACE_HIP(hipDeviceSynchronize, DEVICE_SYNC, (void), ())

void g01_decode_report(void) {
    for (size_t i = 0; i < used; ++i) {
        const decode *d = &samples[i];
        fprintf(stderr, "G01_TG [%zu,%zu,%" PRIu64 ",%" PRIu64 ",%" PRIu64,
                i, d->width, d->start, d->finish, d->cpu);
        for (unsigned j = 0; j < CATEGORIES; ++j) {
            const tally *t = &d->calls[j];
            fprintf(stderr, ",[%" PRIu64 ",%" PRIu64 ",%" PRIu64 "]",
                    t->count, t->ns, t->longest_ns);
        }
        fputs("]\n", stderr);
    }
}
