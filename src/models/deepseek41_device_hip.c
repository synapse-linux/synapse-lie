/* SPDX-License-Identifier: MIT */
#include "deepseek41_runtime.h"
#include "lie/memory_live.h"
#include <hip/hip_runtime_api.h>
#include <rocblas/rocblas.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <unistd.h>

#define MIB UINT64_C(1048576)
enum { CACHE_STAGING = 2, CACHE_ALLOCATIONS = LIE_DEEPSEEK41_EXPERT_PARTS + CACHE_STAGING };
enum { READY_DEVICE, READY_ENGRAM, READY_COUNT = READY_ENGRAM + LIE_DEEPSEEK41_ENGRAM_COUNT };

typedef struct {
    void *pointer;
    uint64_t bytes;
    uint32_t host;
} cache_allocation;

typedef struct {
    hipEvent_t event;
    bool used;
} cache_event;

struct lie_deepseek41_gpu {
    const lie_deepseek41_model_metadata *metadata;
    lie_deepseek41_model_metadata_info info;
    const lie_deepseek41_resident_plan *fixed;
    lie_deepseek41_runtime_plan plan;
    lie_deepseek41_engram *engram;
    lie_deepseek41_forward_config forward;
    lie_deepseek41_forward_hip hip;
    int ready;
    bool described, admitted;
    lie_wake *notice;
    hipStream_t upload, compute;
    hipEvent_t completion;
    rocblas_handle blas;
    void *resident, *scratch, *kv, *workspace, *transfer;
    cache_allocation cache[CACHE_ALLOCATIONS];
    cache_event events[LIE_EXPERT_CACHE_MAX_REQUESTS + CACHE_STAGING];
};

static lie_status error(lie_error *e, lie_status status, const char *message) {
    if (e)
        snprintf(e->message, sizeof(e->message), "%s", message);
    return status;
}

static lie_status hip_status(lie_error *e, hipError_t rc, const char *action) {
    if (rc == hipSuccess)
        return LIE_OK;
    if (e)
        snprintf(e->message, sizeof(e->message), "DeepSeek V4.1 %s failed with HIP status %d", action, (int)rc);
    return rc == hipErrorOutOfMemory ? LIE_RESOURCE_LIMIT : LIE_BACKEND_FAILED;
}

static lie_status blas_status(lie_error *e, rocblas_status rc, const char *action) {
    if (rc == rocblas_status_success)
        return LIE_OK;
    if (e)
        snprintf(e->message, sizeof(e->message), "DeepSeek V4.1 %s failed with rocBLAS status %d", action, (int)rc);
    return LIE_BACKEND_FAILED;
}

static void wake_gpu(void *notice) { lie_wake_signal(notice); }

static lie_status watch(int ready, int source, uint32_t identity, lie_error *e) {
    struct epoll_event event = {.events = EPOLLIN | EPOLLET, .data = {.u32 = identity}};
    if (source < 0 || epoll_ctl(ready, EPOLL_CTL_ADD, source, &event))
        return error(e, LIE_BACKEND_FAILED, "Cannot watch DeepSeek V4.1 readiness");
    return LIE_OK;
}

lie_status lie_deepseek41_gpu_open(const lie_deepseek41_model_metadata *metadata,
    const lie_deepseek41_model_metadata_info *info, const lie_deepseek41_resident_plan *fixed,
    const lie_deepseek41_runtime_plan *plan, lie_deepseek41_gpu **out, lie_error *e) {
    if (!metadata || !info || !info->catalog || !info->model_domain || !fixed ||
        !plan || !plan->reserved_bytes || !out || *out)
        return error(e, LIE_INVALID, "Invalid DeepSeek V4.1 device owner");
    lie_deepseek41_gpu *g = calloc(1, sizeof(*g));
    if (!g)
        return error(e, LIE_RESOURCE_LIMIT, "Cannot allocate DeepSeek V4.1 device owner");
    g->metadata = metadata;
    g->info = *info;
    g->fixed = fixed;
    g->plan = *plan;
    g->ready = -1;
    const lie_wake_options options = {.watchdog_ms = 1000u, .memory_budget_bytes = lie_wake_storage()};
    lie_status rc = lie_wake_create(&options, &g->notice, e);
    if (rc == LIE_OK) {
        g->ready = epoll_create1(EPOLL_CLOEXEC);
        rc = watch(g->ready, lie_wake_fd(g->notice, LIE_WAKE_NOTICE), READY_DEVICE, e);
    }
    if (rc != LIE_OK) {
        if (g->ready >= 0)
            (void)close(g->ready);
        (void)lie_wake_close(&g->notice, NULL);
        free(g);
        return rc;
    }
    *out = g;
    return LIE_OK;
}

int lie_deepseek41_gpu_fd(const lie_deepseek41_gpu *g) { return g ? g->ready : -1; }

static lie_status allocate(void *context, uint64_t bytes, uint32_t host, void **out, lie_error *e) {
    lie_deepseek41_gpu *g = context;
    if (!g->described || g->admitted || !bytes || bytes > SIZE_MAX || host > 1u || !out || *out)
        return error(e, LIE_INVALID, "Invalid DeepSeek V4.1 expert arena allocation");
    const unsigned first = host ? LIE_DEEPSEEK41_EXPERT_PARTS : 0u;
    const unsigned count = host ? CACHE_STAGING : LIE_DEEPSEEK41_EXPERT_PARTS;
    for (unsigned i = first; i < first + count; ++i) {
        cache_allocation *a = g->cache + i;
        if (a->pointer)
            continue;
        const hipError_t rc = host ? hipHostMalloc(out, (size_t)bytes, hipHostMallocDefault) :
            hipMalloc(out, (size_t)bytes);
        if (*out)
            *a = (cache_allocation){*out, bytes, host};
        return hip_status(e, rc, "expert arena allocation");
    }
    return error(e, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 expert arena slots exhausted");
}

static lie_status release(void *context, void *pointer, uint32_t host, lie_error *e) {
    lie_deepseek41_gpu *g = context;
    for (unsigned i = 0; pointer && i < CACHE_ALLOCATIONS; ++i) {
        cache_allocation *a = g->cache + i;
        if (a->pointer != pointer || a->host != host)
            continue;
        const hipError_t rc = host ? hipHostFree(pointer) : hipFree(pointer);
        if (rc == hipSuccess)
            *a = (cache_allocation){0};
        return hip_status(e, rc, "expert arena release");
    }
    return error(e, LIE_INVALID, "Foreign DeepSeek V4.1 expert arena");
}

static lie_status acquire_event(lie_deepseek41_gpu *g, void **out, cache_event **event, lie_error *e) {
    if (!g->admitted || !out || *out)
        return error(e, LIE_INVALID, "Invalid DeepSeek V4.1 expert event destination");
    for (size_t i = 0; i < sizeof(g->events) / sizeof(g->events[0]); ++i) {
        cache_event *slot = g->events + i;
        if (slot->used)
            continue;
        slot->used = true;
        *event = slot;
        *out = slot; /* A failed enqueue still returns the retired-after-fence owner. */
        const hipError_t rc = slot->event ? hipSuccess : hipEventCreateWithFlags(&slot->event, hipEventDisableTiming);
        return hip_status(e, rc, "expert event creation");
    }
    return error(e, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 expert events exhausted");
}

static lie_status record(lie_deepseek41_gpu *g, cache_event *event, hipStream_t stream, lie_error *e) {
    hipError_t rc = hipEventRecord(event->event, stream);
    if (rc != hipSuccess)
        return hip_status(e, rc, "expert event record");
    rc = hipLaunchHostFunc(stream, wake_gpu, g->notice);
    return hip_status(e, rc, "expert completion notification");
}

static lie_status copy(void *context, void *device, const void *host, size_t bytes, void **out, lie_error *e) {
    lie_deepseek41_gpu *g = context;
    cache_event *event = NULL;
    lie_status rc = acquire_event(g, out, &event, e);
    if (rc == LIE_OK)
        rc = hip_status(e, hipMemcpyAsync(device, host, bytes, hipMemcpyHostToDevice, g->upload), "expert copy");
    return rc == LIE_OK ? record(g, event, g->upload, e) : rc;
}

static lie_status consumer(void *context, uintptr_t queue, void **out, lie_error *e) {
    lie_deepseek41_gpu *g = context;
    if (!g->compute || queue != (uintptr_t)g->compute)
        return error(e, LIE_INVALID, "Foreign DeepSeek V4.1 expert consumer queue");
    cache_event *event = NULL;
    const lie_status rc = acquire_event(g, out, &event, e);
    return rc == LIE_OK ? record(g, event, g->compute, e) : rc;
}

static lie_status poll_event(void *context, void *event, uint32_t *done, lie_error *e) {
    (void)context;
    const cache_event *slot = event;
    const hipError_t rc = hipEventQuery(slot->event);
    if (rc != hipSuccess && rc != hipErrorNotReady)
        return hip_status(e, rc, "expert completion query");
    *done = rc == hipSuccess;
    return LIE_OK;
}

static lie_status release_event(void *context, void **event, lie_error *e) {
    (void)context;
    (void)e;
    cache_event *slot = *event;
    slot->used = false;
    *event = NULL;
    return LIE_OK;
}

lie_status lie_deepseek41_gpu_drain(lie_deepseek41_gpu *g, lie_error *e) {
    if (!g)
        return LIE_OK;
    lie_status rc = g->upload ? hip_status(e, hipStreamSynchronize(g->upload), "upload drain") : LIE_OK;
    if (rc == LIE_OK && g->compute)
        rc = hip_status(e, hipStreamSynchronize(g->compute), "compute drain");
    return rc;
}

static lie_status drain_cache(void *context, lie_error *e) {
    return lie_deepseek41_gpu_drain(context, e);
}

lie_status lie_deepseek41_gpu_regions(lie_deepseek41_gpu *g, lie_region_resources *out, lie_error *e) {
    if (!g || g->described || !out)
        return error(e, LIE_INVALID, "Invalid DeepSeek V4.1 region resource query");
    int ordinal = -1;
    hipDeviceProp_t props;
    size_t free_bytes = 0, device_bytes = 0;
    hipError_t status = hipGetDevice(&ordinal);
    if (status == hipSuccess)
        status = hipGetDeviceProperties(&props, ordinal);
    if (status != hipSuccess)
        return hip_status(e, status, "device identity query");
    if (strncmp(props.gcnArchName, "gfx1151", 7) ||
        (props.gcnArchName[7] != 0 && props.gcnArchName[7] != ':') || !props.integrated)
        return error(e, LIE_UNSUPPORTED, "DeepSeek V4.1 requires integrated gfx1151 HIP");
    status = hipMemGetInfo(&free_bytes, &device_bytes);
    if (status != hipSuccess)
        return hip_status(e, status, "device memory query");
    uint64_t host_bytes = 0, host_free = 0;
    uint32_t known = 0;
    lie_status rc = lie_memory_live_read_host(&host_bytes, &host_free, &known, e);
    if (rc != LIE_OK)
        return rc;
    if (!known || !device_bytes || !free_bytes || !host_bytes || !host_free ||
        free_bytes > device_bytes || host_free > host_bytes)
        return error(e, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 requires a known UMA memory budget");
    const lie_memory_live_options opts = {LIE_MEMORY_LIVE_ABI, sizeof(opts), 0u, 0.0};
    const lie_memory_live_observation observed = {
        .device_total_bytes = device_bytes, .device_free_bytes = free_bytes,
        .host_total_bytes = host_bytes, .host_available_bytes = host_free, .host_known = 1u, .integrated = 1u
    };
    lie_memory_live_result live;
    rc = lie_memory_live_calculate(&opts, &observed, &live, e);
    if (rc != LIE_OK)
        return rc;
    if (!live.available_bytes)
        return error(e, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 UMA is below the host memory reserve");

    lie_region_resources resources = {
        .abi_version = LIE_REGION_EXECUTION_ABI, .struct_bytes = sizeof(resources),
        .max_keys = g->plan.session.max_rows * LIE_DEEPSEEK41_EXPERTS_PER_TOKEN,
        .max_calls = 1u, .minimum_live_bundles = 1u, .max_window_keys = g->plan.session.routed_capacity,
        .topology = LIE_EXPERT_TOPOLOGY_UNIFIED,
        .recommended_bytes = device_bytes < host_bytes ? device_bytes : host_bytes,
        .available_bytes = free_bytes < live.available_bytes ? free_bytes : live.available_bytes,
        .reserved_bytes = g->plan.reserved_bytes,
        .host_metadata_budget = 32u * MIB, .host_staging_budget = 32u * MIB,
        .memory = {
            LIE_EXPERT_CACHE_ABI, sizeof(lie_expert_cache_backend), g, allocate, release, copy, consumer,
            poll_event, release_event, drain_cache
        }
    };
    rc = lie_deepseek41_region_resources_bind(&g->info.expert_sources, &resources, out, e);
    g->described = rc == LIE_OK;
    return rc;
}

static lie_status open_compute(lie_deepseek41_gpu *g, lie_error *e) {
    hipError_t rc = hipStreamCreateWithFlags(&g->upload, hipStreamNonBlocking);
    if (rc == hipSuccess)
        rc = hipStreamCreateWithFlags(&g->compute, hipStreamNonBlocking);
    if (rc == hipSuccess)
        rc = hipEventCreateWithFlags(&g->completion, hipEventDisableTiming);
    if (rc == hipSuccess)
        rc = hipMalloc(&g->workspace, g->plan.blas_workspace_bytes);
    if (rc != hipSuccess)
        return hip_status(e, rc, "stream or workspace creation");
    rocblas_status b = rocblas_create_handle(&g->blas);
    if (b == rocblas_status_success)
        b = rocblas_set_stream(g->blas, g->compute);
    if (b == rocblas_status_success)
        b = rocblas_set_workspace(g->blas, g->workspace, g->plan.blas_workspace_bytes);
    return blas_status(e, b, "Engram handle creation");
}

static lie_status load_arenas(lie_deepseek41_gpu *g, lie_error *e) {
    hipError_t rc = hipMalloc(&g->resident, g->plan.fixed_bytes);
    if (rc == hipSuccess)
        rc = hipMalloc(&g->scratch, g->plan.session.scratch_bytes);
    if (rc == hipSuccess)
        rc = hipMalloc(&g->kv, g->plan.session.kv_bytes);
    if (rc == hipSuccess)
        rc = hipHostMalloc(&g->transfer, g->plan.transfer_bytes, hipHostMallocDefault);
    if (rc != hipSuccess)
        return hip_status(e, rc, "resident, scratch or token arena allocation");
    const size_t staging_bytes = LIE_DEEPSEEK41_RESIDENT_TRANSFER_BYTES;
    void *staging = malloc(staging_bytes);
    if (!staging)
        return error(e, LIE_RESOURCE_LIMIT, "Cannot allocate DeepSeek V4.1 resident staging");
    const lie_deepseek41_device_span fixed = {g->resident, g->plan.fixed_bytes};
    const lie_status loaded = lie_hip_deepseek41_resident_load(g->fixed, fixed, staging, staging_bytes,
                                                               &g->forward.arenas.fixed, e);
    free(staging);
    return loaded;
}

static lie_status open_engram(lie_deepseek41_gpu *g, lie_error *e) {
    lie_status rc = lie_deepseek41_model_engram_open(g->metadata, &g->plan.engram, &g->engram, e);
    for (unsigned i = 0; rc == LIE_OK && i < LIE_DEEPSEEK41_ENGRAM_COUNT; ++i) {
        lie_row_reader *reader = lie_deepseek41_engram_reader(g->engram, i);
        if (!lie_row_reader_admits(reader, g->plan.engram.max_rows))
            return error(e, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 Engram reader cannot admit the full chunk");
        rc = watch(g->ready, lie_row_reader_fd(reader), READY_ENGRAM + i, e);
    }
    return rc;
}

lie_status lie_deepseek41_gpu_admit(lie_deepseek41_gpu *g, lie_error *e) {
    if (!g || !g->described || g->admitted || g->upload)
        return error(e, LIE_INVALID, "Invalid DeepSeek V4.1 device admission state");
    for (unsigned i = 0; i < CACHE_ALLOCATIONS; ++i)
        if (!g->cache[i].pointer)
            return error(e, LIE_INVALID, "DeepSeek V4.1 expert cache was not allocated by the core");

    lie_status rc = open_compute(g, e);
    if (rc == LIE_OK)
        rc = open_engram(g, e);
    if (rc == LIE_OK)
        rc = load_arenas(g, e);
    if (rc != LIE_OK)
        return rc;

    g->hip = (lie_deepseek41_forward_hip){g->compute, g->completion, g->blas, g->notice};
    if (!lie_hip_deepseek41_forward_device(&g->hip, &g->forward.device))
        return error(e, LIE_BACKEND_FAILED, "Cannot bind DeepSeek V4.1 numerical transport");
    g->forward.catalog = g->info.catalog;
    g->forward.engram = g->engram;
    g->forward.layout = &g->plan.session;
    g->forward.model_domain = g->info.model_domain;
    g->forward.arenas.kv = (lie_deepseek41_device_span){g->kv, g->plan.session.kv_bytes};
    g->forward.arenas.scratch = (lie_deepseek41_device_span){g->scratch, g->plan.session.scratch_bytes};
    for (unsigned i = 0; i < LIE_DEEPSEEK41_EXPERT_PARTS; ++i)
        g->forward.expert_arena_bytes[i] = g->cache[i].bytes;
    g->admitted = true;
    return LIE_OK;
}

lie_status lie_deepseek41_gpu_progress(lie_deepseek41_gpu *g, lie_error *e) {
    if (!g)
        return error(e, LIE_INVALID, "Missing DeepSeek V4.1 readiness owner");
    struct epoll_event events[READY_COUNT];
    int count;
    do {
        count = epoll_wait(g->ready, events, READY_COUNT, 0);
    } while (count < 0 && errno == EINTR);
    if (count < 0)
        return error(e, LIE_BACKEND_FAILED, "Cannot collect DeepSeek V4.1 readiness");
    for (int i = 0; i < count; ++i) {
        const uint32_t source = events[i].data.u32;
        if ((events[i].events & (EPOLLERR | EPOLLHUP)) || source >= READY_COUNT)
            return error(e, LIE_BACKEND_FAILED, "DeepSeek V4.1 readiness descriptor failed");
        if (source == READY_DEVICE) {
            lie_wake_events wake;
            const lie_status rc = lie_wake_drain(g->notice, &wake, e);
            if (rc != LIE_OK)
                return rc;
        } else if (lie_row_reader_drain(lie_deepseek41_engram_reader(g->engram, source - READY_ENGRAM)) != LIE_ROW_OK) {
            return error(e, LIE_BACKEND_FAILED, "Cannot drain DeepSeek V4.1 Engram readiness");
        }
    }
    return LIE_OK;
}

lie_status lie_deepseek41_gpu_forward_begin(lie_deepseek41_gpu *g, lie_deepseek41_frontier *frontier,
    const int32_t *tokens, uint32_t rows, bool prefill, lie_deepseek41_forward **out, lie_error *e) {
    if (!g || !g->admitted)
        return error(e, LIE_INVALID, "DeepSeek V4.1 device owner is not admitted");
    return lie_deepseek41_forward_begin(&g->forward, frontier, tokens, rows, prefill,
                                        g->transfer, g->plan.transfer_bytes, out, e);
}

lie_status lie_deepseek41_gpu_close(lie_deepseek41_gpu **ptr, lie_error *e) {
    if (!ptr || !*ptr)
        return LIE_OK;
    lie_deepseek41_gpu *g = *ptr;
    for (unsigned i = 0; i < CACHE_ALLOCATIONS; ++i)
        if (g->cache[i].pointer)
            return error(e, LIE_INVALID, "DeepSeek V4.1 expert allocations still belong to the core");
    for (size_t i = 0; i < sizeof(g->events) / sizeof(g->events[0]); ++i)
        if (g->events[i].used)
            return error(e, LIE_INVALID, "DeepSeek V4.1 expert event remains borrowed");
    lie_status rc = lie_deepseek41_gpu_drain(g, e);
    if (rc != LIE_OK)
        return rc;
    g->admitted = false;
    if (lie_deepseek41_engram_close(&g->engram, NULL) != LIE_ROW_OK)
        return error(e, LIE_BACKEND_FAILED, "Cannot retire DeepSeek V4.1 Engram readers");
    if (g->blas) {
        rc = blas_status(e, rocblas_destroy_handle(g->blas), "Engram handle release");
        if (rc != LIE_OK)
            return rc;
        g->blas = NULL;
    }
#define RETIRE(handle, call, message) \
    do { \
        if (handle) { \
            rc = hip_status(e, call(handle), message); \
            if (rc != LIE_OK) return rc; \
            handle = NULL; \
        } \
    } while (0)
    for (size_t i = 0; i < sizeof(g->events) / sizeof(g->events[0]); ++i)
        RETIRE(g->events[i].event, hipEventDestroy, "expert event release");
    RETIRE(g->completion, hipEventDestroy, "forward event release");
    RETIRE(g->compute, hipStreamDestroy, "compute stream release");
    RETIRE(g->upload, hipStreamDestroy, "upload stream release");
    RETIRE(g->workspace, hipFree, "workspace release");
    RETIRE(g->kv, hipFree, "KV release");
    RETIRE(g->scratch, hipFree, "scratch release");
    RETIRE(g->resident, hipFree, "resident weight release");
    RETIRE(g->transfer, hipHostFree, "transfer storage release");
#undef RETIRE
    if (g->ready >= 0) {
        const int fd = g->ready;
        g->ready = -1;
        if (close(fd))
            return error(e, LIE_BACKEND_FAILED, "Cannot close DeepSeek V4.1 readiness");
    }
    rc = lie_wake_close(&g->notice, e);
    if (rc == LIE_OK) {
        *ptr = NULL;
        free(g);
    }
    return rc;
}
