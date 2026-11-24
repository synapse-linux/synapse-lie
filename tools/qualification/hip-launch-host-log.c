/* SPDX-License-Identifier: MIT */
/* Private bounded host observation. No GPU calls, allocation or model work. */
#define _GNU_SOURCE
#include "hip-launch-host-log.h"
#include <fcntl.h>
#include <inttypes.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#ifndef LIE_DIAG_HIP_HOST_CAPACITY
#define LIE_DIAG_HIP_HOST_CAPACITY 131072u
#endif
typedef struct {
    uint64_t begin, end;
    uintptr_t function;
    unsigned kind, thread, grid[3], block[3];
    int result;
    atomic_bool complete;
} record;
static record records[LIE_DIAG_HIP_HOST_CAPACITY];
static atomic_bool active;
static atomic_uint count, errors;
static char output_path[4096];
static uint64_t main_start;
static uintptr_t executable_base;
static _Thread_local unsigned thread_id;
static uint64_t now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) {
        atomic_fetch_add_explicit(&errors, 1, memory_order_relaxed);
        return 0;
    }
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}
bool lie_diag_hip_host_start(const char *path, uintptr_t image_base) {
    if (!path || path[0] != '/' || strnlen(path, sizeof(output_path)) >= sizeof(output_path))
        return false;
    bool expected = false;
    if (!atomic_compare_exchange_strong(&active, &expected, true)) return false;
    memcpy(output_path, path, strlen(path) + 1);
    atomic_store(&count, 0);
    atomic_store(&errors, 0);
    executable_base = image_base;
    main_start = now();
    return main_start != 0;
}
uint32_t lie_diag_hip_host_begin(unsigned kind, uintptr_t function,
                               const unsigned grid[3], const unsigned block[3]) {
    if (!atomic_load_explicit(&active, memory_order_relaxed)) return 0;
    if ((kind != LIE_DIAG_HIP_LAUNCH && kind != LIE_DIAG_HIP_STREAM_SYNC) ||
        (kind == LIE_DIAG_HIP_LAUNCH && (!function || !grid || !block))) {
        atomic_fetch_add_explicit(&errors, 1, memory_order_relaxed);
        return 0;
    }
    unsigned slot = atomic_fetch_add_explicit(&count, 1, memory_order_relaxed);
    if (slot >= LIE_DIAG_HIP_HOST_CAPACITY) return 0;
    record *r = &records[slot];
    atomic_store_explicit(&r->complete, false, memory_order_relaxed);
    if (!thread_id) thread_id = (unsigned)syscall(SYS_gettid);
    r->kind = kind; r->function = function; r->thread = thread_id;
    for (unsigned i = 0; i < 3; ++i) {
        r->grid[i] = grid ? grid[i] : 0;
        r->block[i] = block ? block[i] : 0;
    }
    r->begin = now();
    return slot + 1;
}
void lie_diag_hip_host_end(uint32_t token, int actual_result) {
    if (!token) return;
    if (token > LIE_DIAG_HIP_HOST_CAPACITY || token > atomic_load(&count)) {
        atomic_fetch_add_explicit(&errors, 1, memory_order_relaxed);
        return;
    }
    record *r = &records[token - 1];
    if (atomic_load_explicit(&r->complete, memory_order_acquire)) {
        atomic_fetch_add_explicit(&errors, 1, memory_order_relaxed);
        return;
    }
    r->end = now(); r->result = actual_result;
    atomic_store_explicit(&r->complete, true, memory_order_release);
}
bool lie_diag_hip_host_finish(int actual_main_exit) {
    if (!atomic_exchange(&active, false)) return false;
    const uint64_t main_end = now();
    const unsigned n = atomic_load(&count), lost = n > LIE_DIAG_HIP_HOST_CAPACITY ?
        n - LIE_DIAG_HIP_HOST_CAPACITY : 0;
    const unsigned kept = n - lost;
    bool good = !lost && !atomic_load(&errors);
    int fd = open(output_path, O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW, 0600);
    if (fd < 0) return false;
    FILE *f = fdopen(fd, "w");
    if (!f) { close(fd); return false; }
    if (fprintf(f, "{\"event\":\"identity\",\"schema\":\"synapse-lie.hip-host-launch.v1\","
                "\"pid\":%ld,\"image_base\":%"PRIuPTR",\"main_begin_ns\":%"PRIu64",\"main_end_ns\":%"PRIu64","
                "\"actual_main_exit\":%d,\"records\":%u,\"overflow\":%u,"
                "\"performance_assessed\":false}\n", (long)getpid(), executable_base, main_start, main_end,
                actual_main_exit, kept, lost) < 0) good = false;
    for (unsigned i = 0; i < kept; ++i) {
        record *r = &records[i];
        if (!atomic_load_explicit(&r->complete, memory_order_acquire)) {
            good = false;
            if (fprintf(f, "{\"event\":\"incomplete\",\"slot\":%u}\n", i) < 0) good = false;
            continue;
        }
        if (!r->begin || r->end < r->begin) good = false;
        if (fprintf(f, "{\"event\":\"api\",\"slot\":%u,\"kind\":%u,\"thread\":%u,"
                    "\"function\":%"PRIuPTR",\"begin_ns\":%"PRIu64",\"end_ns\":%"PRIu64","
                    "\"actual_result\":%d,\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u]}\n",
                    i,r->kind,r->thread,r->function,r->begin,r->end,r->result,
                    r->grid[0],r->grid[1],r->grid[2],r->block[0],r->block[1],r->block[2]) < 0)
            good = false;
    }
    if (fprintf(f, "{\"event\":\"complete\",\"passed\":%s,\"errors\":%u}\n",
                good ? "true" : "false", atomic_load(&errors)) < 0) good = false;
    if (fclose(f) != 0) good = false;
    return good;
}
