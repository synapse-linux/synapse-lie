// SPDX-License-Identifier: MIT
// CPU-only failure injection using the actual HIP declarations, without a runtime.
#include <assert.h>
#include <stdint.h>
#define main pages_main
#include "context_pages.c"
#undef main

enum { GRAIN = 4096 };
static unsigned char pages[2 * GRAIN];
static int calls, fail_at, handles, live, stream, graph, executable, capture, address;
static bool supported = true, corrupt;
static int launches;

#define STEP() do { if (++calls == fail_at) return hipErrorInvalidValue; } while (0)
#define OK() return hipSuccess
#define ID(t, n) ((t)(uintptr_t)(n))

hipError_t hipSetDevice(int id) { assert(id == 0); STEP(); OK(); }
hipError_t hipGetDevice(int *id) { STEP(); *id = 0; OK(); }
hipError_t hipRuntimeGetVersion(int *v) { STEP(); *v = 1; OK(); }
hipError_t hipDriverGetVersion(int *v) { STEP(); *v = 1; OK(); }
hipError_t hipDeviceGetAttribute(int *out, hipDeviceAttribute_t attr, int id) {
    assert(!id && attr == hipDeviceAttributeVirtualMemoryManagementSupported);
    STEP(); *out = supported; OK();
}
hipError_t hipMemGetAllocationGranularity(size_t *n, const hipMemAllocationProp *p,
                                         hipMemAllocationGranularity_flags f) {
    assert(!p->location.id && p->location.type == hipMemLocationTypeDevice);
    assert(p->type == hipMemAllocationTypePinned && f == hipMemAllocationGranularityMinimum);
    STEP(); *n = GRAIN; OK();
}
hipError_t hipMemAddressReserve(void **ptr, size_t n, size_t align, void *at, unsigned long long f) {
    assert(!address && !align && !at && !f && n == (256u << 20));
    STEP(); address = 1; *ptr = pages; OK();
}
hipError_t hipMemAddressFree(void *p, size_t n) {
    assert(address && p == pages && n == (256u << 20) && !handles && !live);
    address = 0; STEP(); OK();
}
hipError_t hipMemCreate(hipMemGenericAllocationHandle_t *h, size_t n,
                        const hipMemAllocationProp *p, unsigned long long f) {
    assert(address && !capture && handles < 2 && n == GRAIN && !p->location.id && !f);
    STEP(); *h = ID(hipMemGenericAllocationHandle_t, ++handles); OK();
}
hipError_t hipMemMap(void *p, size_t n, size_t offset, hipMemGenericAllocationHandle_t h,
                     unsigned long long f) {
    assert(p == pages + live * GRAIN && n == GRAIN && !offset && !f);
    assert(h == ID(hipMemGenericAllocationHandle_t, live + 1));
    STEP(); ++live; OK();
}
hipError_t hipMemSetAccess(void *p, size_t n, const hipMemAccessDesc *d, size_t count) {
    assert(p == pages + (live - 1) * GRAIN && n == GRAIN && count == 1);
    assert(d->flags == hipMemAccessFlagsProtReadWrite);
    STEP(); OK();
}
hipError_t hipMemUnmap(void *p, size_t n) {
    assert(!stream && !graph && !executable && live && n == GRAIN);
    assert(p == pages + (live - 1) * GRAIN);
    --live; STEP(); OK();
}
hipError_t hipMemRelease(hipMemGenericAllocationHandle_t h) {
    assert(handles > live && h == ID(hipMemGenericAllocationHandle_t, handles));
    --handles; STEP(); OK();
}
hipError_t hipStreamCreateWithFlags(hipStream_t *s, unsigned int flags) {
    assert(!stream && flags == hipStreamNonBlocking);
    STEP(); stream = 1; *s = ID(hipStream_t, 1); OK();
}
hipError_t hipStreamDestroy(hipStream_t s) {
    assert(s && stream && !capture && !executable && !graph);
    stream = 0; STEP(); OK();
}
hipError_t hipStreamSynchronize(hipStream_t s) {
    assert(s && stream && !capture); STEP(); OK();
}
hipError_t hipStreamBeginCapture(hipStream_t s, hipStreamCaptureMode mode) {
    assert(s && stream && !capture && mode == hipStreamCaptureModeThreadLocal);
    STEP(); capture = 1; OK();
}
hipError_t hipStreamEndCapture(hipStream_t s, hipGraph_t *g) {
    assert(s && capture && !graph); capture = 0;
    STEP(); graph = 1; *g = ID(hipGraph_t, 2); OK();
}
hipError_t hipGraphInstantiate(hipGraphExec_t *out, hipGraph_t g, hipGraphNode_t *node,
                               char *buf, size_t n) {
    assert(g && graph && !executable && !node && !buf && !n);
    STEP(); executable = 1; *out = ID(hipGraphExec_t, 3); OK();
}
hipError_t hipGraphDestroy(hipGraph_t g) {
    assert(g && graph && !executable); graph = 0; STEP(); OK();
}
hipError_t hipGraphExecDestroy(hipGraphExec_t e) {
    assert(e && executable); executable = 0; STEP(); OK();
}
hipError_t hipGraphLaunch(hipGraphExec_t e, hipStream_t s) {
    assert(e && s && stream && executable && live == launches + 1);
    STEP(); ++launches; memset(pages, 0xa5, 16); OK();
}
static void span(const void *p, size_t n) {
    assert((const unsigned char *)p >= pages && (const unsigned char *)p + n <= pages + live * GRAIN);
}
hipError_t hipMemsetAsync(void *p, int value, size_t n, hipStream_t s) {
    assert(s && stream); span(p, n); STEP();
    if (capture) assert(p == pages && value == 0xa5 && n == 16);
    else memset(p, value, n);
    OK();
}
hipError_t hipMemcpy(void *dst, const void *src, size_t n, hipMemcpyKind kind) {
    assert(!capture && (kind == hipMemcpyDeviceToHost || kind == hipMemcpyHostToDevice));
    span(kind == hipMemcpyDeviceToHost ? src : dst, n); STEP();
    memcpy(dst, src, n);
    if (corrupt && kind == hipMemcpyDeviceToHost && launches == 2 && n == 64)
        ((unsigned char *)dst)[32] ^= 1;
    OK();
}
static int run(int inject) {
    calls = launches = 0;
    fail_at = inject;
    memset(pages, 0xff, sizeof pages);
    int rc = probe();
    assert(!handles && !live && !stream && !capture && !graph && !executable && !address);
    return rc;
}
int main(void) {
    supported = false;
    assert(run(0) == 0 && !launches && calls == 5);
    supported = true;
    assert(run(0) == 0 && launches == 2);
    const int steps = calls;
    for (int i = 1; i <= steps; ++i) assert(run(i) == 1);
    corrupt = true;
    assert(run(0) == 1);
    printf("%d injected call failures, one damaged copy and both capability states checked\n", steps);
    return 0;
}
