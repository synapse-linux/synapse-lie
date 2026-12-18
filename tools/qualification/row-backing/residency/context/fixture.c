// SPDX-License-Identifier: MIT
// Test-only HIP leaf. Reserve virtual ranges on the CPU and touch sentinels only.
#define _GNU_SOURCE
#include "context.h"
#include <hip/hip_runtime_api.h>
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

static int calls, inject, maps, allocations, ranges, drains, clear_calls;
static char queue;
#define STEP() do { if (++calls == inject) return hipErrorInvalidValue; } while (0)
#define STREAM ((hipStream_t)(void *)&queue)

hipError_t hipGetDevice(int *out) { STEP(); *out = 0; return hipSuccess; }
hipError_t hipMemGetAllocationGranularity(size_t *n, const hipMemAllocationProp *p,
                                         hipMemAllocationGranularity_flags f) {
    assert(p->location.id == 0 && p->type == hipMemAllocationTypePinned &&
           f == hipMemAllocationGranularityMinimum);
    STEP(); *n = 4096; return hipSuccess;
}
hipError_t hipMemAddressReserve(void **ptr, size_t n, size_t align, void *at, unsigned long long f) {
    assert(!align && !at && !f && n % 4096 == 0);
    STEP();
    *ptr = mmap(NULL, n, PROT_NONE, MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
    assert(*ptr != MAP_FAILED);
    ++ranges;
    return hipSuccess;
}
hipError_t hipMemAddressFree(void *p, size_t n) {
    assert(ranges && p); STEP();
    assert(munmap(p, n) == 0);
    --ranges;
    return hipSuccess;
}
hipError_t hipMemCreate(hipMemGenericAllocationHandle_t *h, size_t n,
                        const hipMemAllocationProp *p, unsigned long long f) {
    assert(ranges && n && !p->location.id && !f);
    STEP();
    *h = malloc(sizeof(size_t));
    assert(*h);
    *(size_t *)(void *)*h = n;
    ++allocations;
    return hipSuccess;
}
hipError_t hipMemMap(void *p, size_t n, size_t offset, hipMemGenericAllocationHandle_t h,
                     unsigned long long f) {
    assert(h && *(size_t *)(void *)h == n && !offset && !f);
    STEP();
    assert(!mprotect(p, n, PROT_READ | PROT_WRITE));
    ((unsigned char *)p)[0] = ((unsigned char *)p)[n - 1] = 0xdd;
    ++maps;
    return hipSuccess;
}
hipError_t hipMemSetAccess(void *p, size_t n, const hipMemAccessDesc *d, size_t count) {
    assert(p && n && count == 1 && d->flags == hipMemAccessFlagsProtReadWrite);
    STEP(); return hipSuccess;
}
hipError_t hipMemUnmap(void *p, size_t n) {
    assert(maps && drains); STEP();
    assert(!mprotect(p, n, PROT_NONE));
    --maps;
    return hipSuccess;
}
hipError_t hipMemRelease(hipMemGenericAllocationHandle_t h) {
    assert(h && allocations > maps); STEP();
    free(h);
    --allocations;
    return hipSuccess;
}
hipError_t hipMemsetAsync(void *p, int value, size_t n, hipStream_t stream) {
    unsigned char *data = p;
    assert(stream == STREAM && value == 0 && data[0] == 0xdd && data[n - 1] == 0xdd);
    STEP();
    data[0] = data[n - 1] = 0;
    ++clear_calls;
    return hipSuccess;
}

static lie_status wait_queue(void *c, void *stream, lie_error *e) {
    assert(!c && stream == STREAM); (void)e;
    if (++calls == inject) return LIE_BACKEND_FAILED;
    ++drains;
    return LIE_OK;
}
static lie_status ordinary(void *c, const lie_gpu_resource_request *q, void **out, lie_error *e) {
    (void)c; (void)e; assert(q->bytes == 16);
    *out = malloc(q->bytes);
    return *out ? LIE_OK : LIE_RESOURCE_LIMIT;
}
static lie_status clear(void *c, lie_gpu_resource_kind k, void *p, size_t n, void *s, bool a, lie_error *e) {
    (void)c; (void)e;
    assert(k == LIE_GPU_DEVICE && !s && !a && n == 16);
    memset(p, 0, n);
    return LIE_OK;
}
static lie_status drop_buffer(void *c, lie_gpu_resource_kind k, void *p, lie_error *e) {
    (void)c; (void)e; assert(k == LIE_GPU_DEVICE);
    free(p);
    return LIE_OK;
}

static void *wrong_owner(void *root) {
    assert(g01_context_cover(root, G01_LIMIT + 1, NULL) == LIE_WRONG_OWNER);
    return NULL;
}
static void run(int fault, size_t retire_after) {
    assert(!maps && !allocations && !ranges);
    calls = drains = clear_calls = 0;
    inject = fault;
    const size_t kv = G01_KV * G01_CAPACITY, raw = G01_INDEX * 524288;
    const size_t first = G01_KV * G01_FIRST_ROWS;
    const lie_gpu_resource_options opts = {
        .abi_version = LIE_GPU_RESOURCES_ABI, .struct_bytes = sizeof opts,
        .device_budget = kv + raw + 16
    };
    const lie_gpu_resource_operations ops = {NULL, ordinary, clear, drop_buffer, wait_queue};
    lie_gpu_resources *owner = NULL;
    lie_gpu_resource_info info;
    void *k = NULL, *index = NULL, *other = NULL, *extra = NULL;
    assert(!lie_gpu_resources_open(0, STREAM, &ops, &opts, &owner, NULL));
    assert(g01_context_take(owner, G01_KV, kv - 1, &k, NULL) == LIE_INVALID && !k);
    assert(!lie_gpu_resources_array(owner, 4, 4, 100, &other, NULL, NULL));
    assert(!*(int *)other);
    if (g01_context_take(owner, G01_KV, kv, &k, NULL)) {
        assert(!k); goto failed;
    }
    if (g01_context_take(owner, G01_INDEX, raw, &index, NULL)) {
        assert(!index); goto failed;
    }
    assert(!lie_gpu_resources_inspect(owner, &info, NULL));
    assert(info.device_bytes == kv + raw + 16 && maps == 2 && clear_calls == 2);
    assert(g01_context_take(owner, G01_KV, kv, &extra, NULL) == LIE_RESOURCE_LIMIT && !extra);
    assert(!lie_gpu_resources_validate_span(owner, LIE_GPU_DEVICE, k, first, NULL));
    assert(lie_gpu_resources_validate_span(owner, LIE_GPU_DEVICE, k, first + 1, NULL) == LIE_INVALID);
    assert(lie_gpu_resources_zero(owner, (char *)k + first, 16, NULL) == LIE_INVALID);
    assert(g01_context_cover(owner, G01_CAPACITY + 1, NULL) == LIE_INVALID);
    unsigned char *old = k;
    assert(!old[0] && !old[first - 1] && !((unsigned char *)index)[first / 2 - 1]);
    old[0] = 11;
    old[first - 1] = 42;
    assert(!g01_context_cover(owner, G01_LIMIT, NULL));
    assert(!g01_context_cover(owner, 0, NULL) && !drains && maps == 2);
    if (!fault) {
        pthread_t thread;
        assert(!pthread_create(&thread, NULL, wrong_owner, owner));
        assert(!pthread_join(thread, NULL));
        assert(!lie_gpu_resources_begin_scope(owner, NULL));
        assert(lie_gpu_resources_close(&owner, NULL) == LIE_INVALID && owner);
        assert(!lie_gpu_resources_end_scope(owner, NULL));
    }
    if (retire_after == 1) goto close;
    if (g01_context_cover(owner, G01_LIMIT + 1, NULL)) goto failed;
    assert(drains == 2 && maps == 4 && clear_calls == 4);
    assert(old[0] == 11 && old[first - 1] == 42 && !old[first]);
    unsigned char *rows = index;
    assert(!rows[first / 2] && !rows[first - 1]);
    assert(!lie_gpu_resources_validate_span(owner, LIE_GPU_DEVICE, k, 2 * first, NULL));
    assert(lie_gpu_resources_validate_span(owner, LIE_GPU_DEVICE, k, 2 * first + 1, NULL) == LIE_INVALID);
    assert(lie_gpu_resources_validate_span(owner, LIE_GPU_DEVICE, rows, first + 1, NULL) == LIE_INVALID);
    assert(g01_context_take(owner, G01_KV, kv, &extra, NULL) == LIE_INVALID && !extra);
    // Simulate writing a restored suffix through the boundary. All old
    // bytes, including skips in the predictor, survive a logical rewind.
    unsigned char pattern[64];
    for (size_t j = 0; j < sizeof pattern; ++j) pattern[j] = (unsigned char)(j + 1);
    memcpy(old + first - 32, pattern, sizeof pattern);
    memcpy(rows + first / 2 - 32, pattern, sizeof pattern);
    assert(!g01_context_cover(owner, 2, NULL));
    assert(!g01_context_cover(owner, 2 * G01_FIRST_ROWS - G01_GUARD, NULL));
    assert(maps == 4 && clear_calls == 4 && drains == 2);
    if (retire_after == 2) goto close;
    // A long restore can skip several mapping thresholds in one call.
    if (g01_context_cover(owner, 4 * G01_FIRST_ROWS, NULL)) goto failed;
    assert(maps == 10 && clear_calls == 10 && drains == 4);
    assert(!old[5 * first - 1] && !rows[5 * first / 2 - 1]);
    assert(!memcmp(old + first - 32, pattern, sizeof pattern));
    assert(!memcmp(rows + first / 2 - 32, pattern, sizeof pattern));
    if (g01_context_cover(owner, G01_CAPACITY, NULL)) goto failed;
    assert(maps == 2 * G01_SEGMENTS && clear_calls == maps && drains == 6);
    assert(!old[kv - 1] && !rows[G01_CAPACITY * G01_INDEX - 1]);
    assert(!memcmp(old + first - 32, pattern, sizeof pattern));
    assert(!memcmp(rows + first / 2 - 32, pattern, sizeof pattern));
    assert(!lie_gpu_resources_validate_span(owner, LIE_GPU_DEVICE, k, kv, NULL));
    assert(!lie_gpu_resources_validate_span(owner, LIE_GPU_DEVICE, index, G01_CAPACITY * G01_INDEX, NULL));
    assert(lie_gpu_resources_validate_span(owner, LIE_GPU_DEVICE, index, raw, NULL) == LIE_INVALID);
    assert(lie_gpu_resources_validate_span(owner, LIE_GPU_DEVICE, k, kv + 1, NULL) == LIE_INVALID);
    assert(!g01_context_cover(owner, G01_CAPACITY, NULL) && drains == 6);
    assert(!lie_gpu_resources_inspect(owner, &info, NULL) && info.device_bytes == kv + raw + 16);
    goto close;
failed:
    assert(fault && !lie_gpu_resources_inspect(owner, &info, NULL) && info.failed);
    assert(g01_context_cover(owner, 1, NULL) == LIE_BACKEND_FAILED);
close:
    if (lie_gpu_resources_close(&owner, NULL)) {
        assert(owner && fault);
        assert(!lie_gpu_resources_close(&owner, NULL));
    }
    assert(!owner && !maps && !allocations && !ranges);
}
int main(void) {
    run(0, 1);
    run(0, 2);
    run(0, 0);
    int total = calls;
    for (int i = 1; i <= total; ++i) run(i, 0);
    printf("%d injected failures retired, %d segments, restore and early retirement passed\n",
           total, G01_SEGMENTS);
    return 0;
}
