/* SPDX-License-Identifier: MIT */
/* Private C1 observer. No page touches or advice of its own. */
#define _GNU_SOURCE
#include "lie/executor.h"
#include "lie/qwen_model_construction.h"
#include "lie/weight_upload.h"
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include "indices.inc"

enum { PAGE_BYTES = 4096 };
typedef struct {
    lie_qwen_build_step function;
    void *owner;
} build_proxy;
static struct {
    unsigned char *view;
    dev_t device;
    ino_t inode;
    unsigned char prior[sizeof indices / sizeof *indices];
    unsigned number;
} run;
static atomic_bool enabled;
static atomic_uint_fast64_t calls, overlap, discard, memory_drop, device, host;
static atomic_flag in_sample = ATOMIC_FLAG_INIT;

static uint64_t now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) abort();
    return t.tv_sec * UINT64_C(1000000000) + t.tv_nsec;
}

static uint64_t counter(const char *file, const char *name) {
    FILE *f = fopen(file, "r");
    char line[256];
    uint64_t value = 0;
    if (!f) abort();
    while (fgets(line, sizeof line, f)) {
        if (!strncmp(line, name, strlen(name)) &&
            sscanf(line + strlen(name), "%" SCNu64, &value) == 1) {
            if (fclose(f)) abort();
            return value;
        }
    }
    abort();
}

/* Single construction/sequence owner. Advice and allocations may come from
 * worker threads and only update counters. Reuse the initial and final
 * readings from the ordinary survey to avoid a second scan of these pages. */
static void snapshot(const char *label, const unsigned char *initial, const unsigned char *issue) {
    if (!atomic_load(&enabled)) return;
    if (atomic_flag_test_and_set(&in_sample)) abort();
    int saved = errno;
    uint64_t begin = now();
    size_t lost[2] = {0}, gained[2] = {0}, missing[2] = {0};
    for (size_t i = 0; i < sizeof indices / sizeof *indices; ++i) {
        size_t k = i >= PROMPT_PAGES;
        unsigned char bit;
        if (initial) bit = initial[indices[i]] & 1;
        else if (issue && !k) bit = (issue[i] >> 1) & 1;
        else {
            if (mincore(run.view + (size_t)indices[i] * PAGE_BYTES, 1, &bit)) abort();
            bit &= 1;
        }
        missing[k] += !bit;
        if (!initial) {
            lost[k] += !bit && run.prior[i];
            gained[k] += bit && !run.prior[i];
        }
        run.prior[i] = bit;
    }
    uint64_t end = now();
    uint64_t available = counter("/proc/meminfo", "MemAvailable:");
    uint64_t scans = counter("/proc/vmstat", "pgscan_kswapd ");
    uint64_t direct = counter("/proc/vmstat", "pgscan_direct ");
    fprintf(stderr, "G01_LOAD [%u,\"%s\",%" PRIu64 ",%" PRIu64
            ",%zu,%zu,%zu,%zu,%zu,%zu,%" PRIu64 ",%" PRIu64 ",%" PRIu64
            ",%" PRIuFAST64 ",%" PRIuFAST64 ",%" PRIuFAST64 ",%" PRIuFAST64
            ",%" PRIuFAST64 ",%" PRIuFAST64 "]\n",
            run.number++, label, begin, end, missing[0], lost[0], gained[0],
            missing[1], lost[1], gained[1], available, scans, direct,
            atomic_load(&calls), atomic_load(&overlap), atomic_load(&discard),
            atomic_load(&memory_drop), atomic_load(&device), atomic_load(&host));
    atomic_flag_clear(&in_sample);
    errno = saved;
}

void g01_startup_init(unsigned char *view, const struct stat *st, const unsigned char *initial) {
    if (run.view || !initial || !view || !st) abort();
    run.view = view;
    run.device = st->st_dev;
    run.inode = st->st_ino;
    atomic_store(&enabled, true);
    snapshot("entry", initial, NULL);
}

void g01_startup_issue(size_t pages, const uint32_t *order, const unsigned char *bits) {
    if (pages != PROMPT_PAGES || memcmp(indices, order, pages * sizeof *order)) abort();
    snapshot("issue", NULL, bits);
    atomic_store(&enabled, false);
}

static lie_status stage(void *context, lie_qwen_build_stage s) {
    build_proxy *proxy = context;
    if (s == LIE_QWEN_BUILD_DEVICE) snapshot("device_begin", NULL, NULL);
    lie_status status = proxy->function(proxy->owner, s);
    if (status == LIE_OK && s == LIE_QWEN_BUILD_DEVICE) snapshot("device_end", NULL, NULL);
    if (status == LIE_OK && s == LIE_QWEN_BUILD_EXECUTOR) snapshot("executor_end", NULL, NULL);
    return status;
}

lie_status __real_lie_qwen_model_construct(lie_qwen_build_step, void *, lie_qwen_build_stage *);
lie_status __wrap_lie_qwen_model_construct(lie_qwen_build_step fn, void *owner, lie_qwen_build_stage *failed) {
    if (!fn || !atomic_load(&enabled)) return __real_lie_qwen_model_construct(fn, owner, failed);
    build_proxy proxy = {fn, owner};
    return __real_lie_qwen_model_construct(stage, &proxy, failed);
}

lie_status __real_lie_weight_upload_finish(lie_weight_upload *, lie_error *);
lie_status __wrap_lie_weight_upload_finish(lie_weight_upload *p, lie_error *error) {
    lie_status status = __real_lie_weight_upload_finish(p, error);
    if (status == LIE_OK) snapshot("upload_finish", NULL, NULL);
    return status;
}

lie_status __real_lie_sequence_create(lie_model *, lie_sequence **, lie_error *);
lie_status __wrap_lie_sequence_create(lie_model *m, lie_sequence **seq, lie_error *error) {
    snapshot("sequence_begin", NULL, NULL);
    lie_status status = __real_lie_sequence_create(m, seq, error);
    if (status == LIE_OK) snapshot("sequence_end", NULL, NULL);
    return status;
}

int __real_posix_fadvise(int, off_t, off_t, int);
int __wrap_posix_fadvise(int fd, off_t offset, off_t length, int advice) {
    if (atomic_load(&enabled)) {
        struct stat st;
        int saved = errno;
        if (fstat(fd, &st)) abort();
        if (st.st_dev == run.device && st.st_ino == run.inode) {
            atomic_fetch_add(&calls, 1);
            if (offset >= 0 && length >= 0 && (uint64_t)offset < PLE_END &&
                (!length || (uint64_t)offset + (uint64_t)length > PLE_START)) {
                atomic_fetch_add(&overlap, 1);
                if (advice == POSIX_FADV_DONTNEED) atomic_fetch_add(&discard, 1);
            }
        }
        errno = saved;
    }
    return __real_posix_fadvise(fd, offset, length, advice);
}

int __real_madvise(void *, size_t, int);
int __wrap_madvise(void *address, size_t length, int advice) {
    if (atomic_load(&enabled) && (advice == MADV_DONTNEED || advice == MADV_PAGEOUT ||
                                  advice == MADV_COLD || advice == MADV_FREE))
        atomic_fetch_add(&memory_drop, 1);
    return __real_madvise(address, length, advice);
}

int __real_posix_madvise(void *, size_t, int);
int __wrap_posix_madvise(void *address, size_t length, int advice) {
    if (atomic_load(&enabled) && advice == POSIX_MADV_DONTNEED)
        atomic_fetch_add(&memory_drop, 1);
    return __real_posix_madvise(address, length, advice);
}

/* HIP C ABI. Count successful allocation requests, never infer residency. */
uint32_t __real_hipMalloc(void **, size_t);
uint32_t __wrap_hipMalloc(void **p, size_t n) {
    uint32_t rc = __real_hipMalloc(p, n);
    if (!rc && atomic_load(&enabled)) atomic_fetch_add(&device, n);
    return rc;
}
uint32_t __real_hipHostMalloc(void **, size_t, unsigned);
uint32_t __wrap_hipHostMalloc(void **p, size_t n, unsigned flags) {
    uint32_t rc = __real_hipHostMalloc(p, n, flags);
    if (!rc && atomic_load(&enabled)) atomic_fetch_add(&host, n);
    return rc;
}
