/* SPDX-License-Identifier: MIT */
/* Link the real device owner to host-only HIP/rocBLAS substitutes. The model
 * fixture is sparse and no numerical commands or weight uploads are run. */
#include "deepseek41_runtime.h"
#include "lie/memory_live.h"
#include <hip/hip_runtime_api.h>
#include <rocblas/rocblas.h>
#include <assert.h>
#include <poll.h>
#include <stdlib.h>
#include <string.h>

struct ihipEvent_t { bool ready; };
struct ihipStream_t {
    hipEvent_t event;
    hipHostFn_t callback;
    void *argument;
};
struct _rocblas_handle { hipStream_t stream; };

static size_t allocations, streams, events, handles;
static bool fail_notify, fail_drain;
static hipStream_t computation;

hipError_t hipGetDevice(int *id) { *id = 0; return hipSuccess; }
hipError_t hipGetDeviceProperties(hipDeviceProp_t *p, int id) {
    assert(id == 0);
    memset(p, 0, sizeof(*p));
    strcpy(p->gcnArchName, "gfx1151:sramecc-");
    p->integrated = 1;
    return hipSuccess;
}
hipError_t hipMemGetInfo(size_t *available, size_t *total) {
    *total = UINT64_C(128) << 30;
    *available = UINT64_C(120) << 30;
    return hipSuccess;
}
lie_status lie_memory_live_read_host(uint64_t *total, uint64_t *available, uint32_t *known,
                                    lie_error *e) {
    (void)e;
    *total = UINT64_C(120) << 30;
    *available = UINT64_C(110) << 30;
    *known = 1u;
    return LIE_OK;
}
static hipError_t allocate(void **out, size_t bytes) {
    assert(out && !*out && bytes);
    *out = malloc(bytes);
    if (!*out)
        return hipErrorOutOfMemory;
    ++allocations;
    return hipSuccess;
}
hipError_t hipMalloc(void **out, size_t bytes) {
    assert(bytes);
    return allocate(out, 64u);
}
hipError_t hipHostMalloc(void **out, size_t bytes, unsigned flags) {
    assert(flags == hipHostMallocDefault && bytes <= 1024u * 1024u);
    return allocate(out, bytes);
}
hipError_t hipFree(void *p) {
    assert(p && allocations);
    --allocations;
    free(p);
    return hipSuccess;
}
hipError_t hipHostFree(void *p) { return hipFree(p); }
hipError_t hipStreamCreateWithFlags(hipStream_t *s, unsigned flags) {
    assert(flags == hipStreamNonBlocking && s && !*s);
    *s = calloc(1u, sizeof(**s));
    assert(*s);
    ++streams;
    return hipSuccess;
}
hipError_t hipStreamSynchronize(hipStream_t s) {
    assert(s);
    if (fail_drain)
        return hipErrorUnknown;
    if (s->event) {
        s->event->ready = true;
        s->event = NULL;
    }
    if (s->callback) {
        s->callback(s->argument);
        s->callback = NULL;
    }
    return hipSuccess;
}
hipError_t hipStreamDestroy(hipStream_t s) {
    assert(s && streams && !s->event && !s->callback);
    --streams;
    free(s);
    return hipSuccess;
}
hipError_t hipEventCreateWithFlags(hipEvent_t *ev, unsigned flags) {
    assert(flags == hipEventDisableTiming && ev && !*ev);
    *ev = calloc(1u, sizeof(**ev));
    assert(*ev);
    ++events;
    return hipSuccess;
}
hipError_t hipEventRecord(hipEvent_t ev, hipStream_t s) {
    assert(ev && s && !s->event);
    ev->ready = false;
    s->event = ev;
    return hipSuccess;
}
hipError_t hipEventQuery(hipEvent_t ev) { return ev->ready ? hipSuccess : hipErrorNotReady; }
hipError_t hipEventDestroy(hipEvent_t ev) {
    assert(ev && events);
    --events;
    free(ev);
    return hipSuccess;
}
hipError_t hipMemcpyAsync(void *dst, const void *src, size_t bytes, hipMemcpyKind kind, hipStream_t s) {
    assert(s && kind == hipMemcpyHostToDevice && bytes && bytes <= 64u);
    memcpy(dst, src, bytes);
    return hipSuccess;
}
hipError_t hipLaunchHostFunc(hipStream_t s, hipHostFn_t cb, void *arg) {
    assert(s && cb && !s->callback && arg);
    if (fail_notify)
        return hipErrorUnknown;
    s->callback = cb;
    s->argument = arg;
    return hipSuccess;
}
rocblas_status rocblas_create_handle(rocblas_handle *h) {
    assert(h && !*h);
    *h = calloc(1u, sizeof(**h));
    assert(*h);
    ++handles;
    return rocblas_status_success;
}
rocblas_status rocblas_set_stream(rocblas_handle h, hipStream_t s) {
    h->stream = computation = s;
    return rocblas_status_success;
}
rocblas_status rocblas_set_workspace(rocblas_handle h, void *p, size_t bytes) {
    assert(h->stream && p && bytes);
    return rocblas_status_success;
}
rocblas_status rocblas_destroy_handle(rocblas_handle h) {
    assert(h && handles);
    --handles;
    computation = NULL;
    free(h);
    return rocblas_status_success;
}
lie_status lie_hip_deepseek41_resident_load(const lie_deepseek41_resident_plan *p,
    lie_deepseek41_device_span arena, void *staging, size_t staging_bytes,
    lie_deepseek41_resident_binding *out, lie_error *e) {
    (void)e;
    assert(p && arena.data && arena.bytes && staging && staging_bytes);
    *out = (lie_deepseek41_resident_binding){p, arena};
    return LIE_OK;
}
bool lie_hip_deepseek41_forward_device(lie_deepseek41_forward_hip *h, lie_deepseek41_forward_device *out) {
    assert(h->stream == computation && h->event && h->rocblas && h->notice && out);
    return true; /* The fixture exercises transport and initialization only. */
}

void test_deepseek41_device_transport(const lie_deepseek41_model_metadata *owner,
    const lie_deepseek41_model_metadata_info *info) {
    lie_error error = {0};
    lie_deepseek41_resident_plan *fixed = NULL;
    assert(lie_deepseek41_resident_plan_open(owner, &fixed, &error) == LIE_OK);
    lie_deepseek41_runtime_plan plan;
    assert(lie_deepseek41_runtime_plan_make(&info->config, fixed, 128u, 3u, &plan, &error) == LIE_OK);
    lie_deepseek41_gpu *g = NULL;
    assert(lie_deepseek41_gpu_open(owner, info, fixed, &plan, &g, &error) == LIE_OK);
    assert(g && !allocations && !streams && !events && !handles);
    lie_region_resources resources;
    assert(lie_deepseek41_gpu_regions(g, &resources, &error) == LIE_OK);
    assert(resources.max_calls == 1u && resources.max_keys == 18u && resources.max_window_keys == 18u);
    assert(resources.reserved_bytes == plan.reserved_bytes && resources.available_bytes == (UINT64_C(98) << 30));
    assert(lie_deepseek41_gpu_admit(g, &error) == LIE_INVALID && !streams);

    const lie_expert_cache_backend *b = &resources.memory;
    void *ptr[5] = {0};
    for (unsigned i = 0; i < 5u; ++i)
        assert(b->allocate(b->context, 64u, i >= 3u, ptr + i, &error) == LIE_OK && ptr[i]);
    assert(allocations == 5u);
    assert(lie_deepseek41_gpu_admit(g, &error) == LIE_OK && streams == 2u && handles == 1u);
    assert(lie_deepseek41_gpu_close(&g, &error) == LIE_INVALID && g);

    void *ticket = NULL;
    uint32_t done = 1u;
    memset(ptr[3], 0x3a, 64u);
    assert(b->copy(b->context, ptr[0], ptr[3], 64u, &ticket, &error) == LIE_OK && ticket);
    assert(b->poll(b->context, ticket, &done, &error) == LIE_OK && !done);
    assert(b->drain(b->context, &error) == LIE_OK);
    struct pollfd pfd = {lie_deepseek41_gpu_fd(g), POLLIN, 0};
    assert(poll(&pfd, 1u, 0) == 1 && (pfd.revents & POLLIN));
    assert(lie_deepseek41_gpu_progress(g, &error) == LIE_OK);
    assert(poll(&pfd, 1u, 0) == 0);
    assert(b->poll(b->context, ticket, &done, &error) == LIE_OK && done);
    assert(!memcmp(ptr[0], ptr[3], 64u));
    void *reusable = ticket;
    assert(b->release_event(b->context, &ticket, &error) == LIE_OK && !ticket);
    assert(b->record_consumer(b->context, (uintptr_t)computation + 1u, &ticket, &error) == LIE_INVALID && !ticket);

    fail_notify = true; /* Event retained even when notification enqueue fails. */
    assert(b->record_consumer(b->context, (uintptr_t)computation, &ticket, &error) == LIE_BACKEND_FAILED);
    assert(ticket == reusable && events == 2u);
    fail_drain = true;
    assert(b->drain(b->context, &error) == LIE_BACKEND_FAILED);
    assert(b->poll(b->context, ticket, &done, &error) == LIE_OK && !done);
    fail_notify = fail_drain = false;
    assert(b->drain(b->context, &error) == LIE_OK);
    assert(b->release_event(b->context, &ticket, &error) == LIE_OK && !ticket);
    for (unsigned i = 0; i < 5u; ++i)
        assert(b->release(b->context, ptr[i], i >= 3u, &error) == LIE_OK);
    assert(lie_deepseek41_gpu_close(&g, &error) == LIE_OK && !g);
    assert(!allocations && !streams && !events && !handles);
    lie_deepseek41_resident_plan_close(&fixed);
}
