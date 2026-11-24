/* SPDX-License-Identifier: MIT */
/* Exercise the production HIP launch path with host-only HIP/rocBLAS
 * substitutes. The model fixture is sparse and the logits are synthetic. */
#define _GNU_SOURCE
#include "deepseek41_runtime.h"
#include "lie/core.h"
#include "lie/live_session.h"
#include "lie/memory_live.h"
#include <hip/hip_runtime_api.h>
#include <rocblas/rocblas.h>
#include <assert.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

struct ihipEvent_t { bool ready; };
struct ihipStream_t {
    hipEvent_t event;
    hipHostFn_t callback;
    void *argument;
};
struct _rocblas_handle { hipStream_t stream; };

static size_t allocations, streams, events, handles;
static bool fail_notify, fail_drain, auto_complete;
static hipStream_t computation;
static int32_t next_logit;
static unsigned forwards, enqueues, batched_engram, route_readbacks;
static struct { void *address; size_t bytes; } device_ranges[16];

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
    assert(out && !*out && bytes);
    for (size_t i = 0; i < sizeof(device_ranges) / sizeof(device_ranges[0]); ++i) {
        if (!device_ranges[i].address) {
            void *address = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
                                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (address == MAP_FAILED)
                return hipErrorOutOfMemory;
            device_ranges[i].address = *out = address;
            device_ranges[i].bytes = bytes;
            ++allocations;
            return hipSuccess;
        }
    }
    return hipErrorOutOfMemory;
}
hipError_t hipHostMalloc(void **out, size_t bytes, unsigned flags) {
    assert(flags == hipHostMallocDefault && bytes <= 16u * 1024u * 1024u);
    return allocate(out, bytes);
}
hipError_t hipFree(void *p) {
    assert(p && allocations);
    for (size_t i = 0; i < sizeof(device_ranges) / sizeof(device_ranges[0]); ++i) {
        if (device_ranges[i].address == p) {
            assert(munmap(p, device_ranges[i].bytes) == 0);
            device_ranges[i].address = NULL;
            --allocations;
            return hipSuccess;
        }
    }
    return hipErrorInvalidValue;
}
hipError_t hipHostFree(void *p) {
    assert(p && allocations);
    --allocations;
    free(p);
    return hipSuccess;
}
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
    assert(dst && src && s && bytes);
    if (kind == hipMemcpyDeviceToHost) {
        assert(s == computation);
        if (bytes == LIE_DEEPSEEK41_VOCABULARY * sizeof(float)) {
            assert(enqueues >= LIE_DEEPSEEK41_LAYERS && (uint32_t)next_logit < LIE_DEEPSEEK41_VOCABULARY);
            memset(dst, 0, bytes);
            ((float *)dst)[next_logit] = 42.0f;
            ++forwards;
        } else {
            assert(bytes % (LIE_DEEPSEEK41_EXPERTS_PER_TOKEN * sizeof(int32_t)) == 0);
            ++route_readbacks;
            int32_t *selected = dst;
            for (size_t i = 0; i < bytes / sizeof(*selected); ++i)
                selected[i] = (int32_t)(i % LIE_DEEPSEEK41_EXPERTS);
        }
    } else if (kind == hipMemcpyDeviceToDevice) {
        assert(s == computation);
    } else {
        assert(kind == hipMemcpyHostToDevice);
        if (s != computation && !auto_complete) {
            assert(bytes <= 64u);
            memcpy(dst, src, bytes);
        }
    }
    return hipSuccess;
}

hipError_t hipMemsetAsync(void *dst, int value, size_t bytes, hipStream_t s) {
    assert(dst && value == 0 && bytes && s == computation);
    return hipSuccess;
}

hipError_t hipGetLastError(void) { return hipSuccess; }

static _Thread_local struct {
    dim3 grid, block;
    size_t shared;
    hipStream_t stream;
} config;

hipError_t __hipPushCallConfiguration(dim3 grid, dim3 block, size_t shared, hipStream_t s) {
    assert(!config.stream && s && s == computation);
    config.grid = grid;
    config.block = block;
    config.shared = shared;
    config.stream = s;
    return hipSuccess;
}

hipError_t __hipPopCallConfiguration(dim3 *grid, dim3 *block, size_t *shared, hipStream_t *s) {
    assert(config.stream && grid && block && shared && s);
    *grid = config.grid;
    *block = config.block;
    *shared = config.shared;
    *s = config.stream;
    config.stream = NULL;
    return hipSuccess;
}

hipError_t hipLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args, size_t shared, hipStream_t s) {
    (void)shared;
    assert(fn && args && s && s == computation);
    assert(grid.x && grid.y && grid.z && block.x && block.y && block.z);
    ++enqueues;
    return hipSuccess;
}
hipError_t hipLaunchHostFunc(hipStream_t s, hipHostFn_t cb, void *arg) {
    assert(s && cb && !s->callback && arg);
    if (fail_notify)
        return hipErrorUnknown;
    s->callback = cb;
    s->argument = arg;
    return auto_complete ? hipStreamSynchronize(s) : hipSuccess;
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
rocblas_status rocblas_get_stream(rocblas_handle h, hipStream_t *s) {
    assert(h && h->stream && s);
    *s = h->stream;
    return rocblas_status_success;
}

rocblas_status rocblas_get_pointer_mode(rocblas_handle h, rocblas_pointer_mode *mode) {
    assert(h && mode);
    *mode = rocblas_pointer_mode_host;
    return rocblas_status_success;
}

rocblas_status rocblas_gemm_ex(rocblas_handle h, rocblas_operation op_a, rocblas_operation op_b,
    rocblas_int m, rocblas_int n, rocblas_int k, const void *alpha, const void *a, rocblas_datatype type_a,
    rocblas_int lda, const void *b, rocblas_datatype type_b, rocblas_int ldb, const void *beta,
    const void *c, rocblas_datatype type_c, rocblas_int ldc, void *d, rocblas_datatype type_d,
    rocblas_int ldd, rocblas_datatype compute, rocblas_gemm_algo algo, int32_t solution, uint32_t flags) {
    assert(h && h->stream == computation && op_a == rocblas_operation_transpose && op_b == rocblas_operation_none);
    assert(m == LIE_DEEPSEEK41_ENGRAM_OUTPUT && n > 1 && k == LIE_DEEPSEEK41_ENGRAM_INPUT);
    assert(a && b && c && d == c && lda == k && ldb == k && ldc == m && ldd == m);
    assert(alpha && *(const float *)alpha == 1.0f && beta && *(const float *)beta == 0.0f);
    assert(type_a == rocblas_datatype_f16_r && type_b == type_a &&
           type_c == rocblas_datatype_f32_r && type_d == type_c && compute == type_d);
    assert(algo == rocblas_gemm_algo_standard && solution == 0 && flags == 0);
    ++batched_engram;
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

static void poll_window(lie_model *model, const lie_region_api *api, uint64_t id,
    uint64_t serial, uint32_t start) {
    assert(hipStreamSynchronize(computation) == hipSuccess);
    uint32_t done = 0;
    for (unsigned attempt = 0; !done && attempt < 10u; ++attempt) {
        assert(api->progress(model, NULL) == LIE_OK);
        assert(api->poll(model, id, serial, start, &done, NULL) == LIE_OK);
        if (!done) {
            struct pollfd p = {api->ready_fd, POLLIN, 0};
            assert(poll(&p, 1, 1000) > 0);
        }
    }
    assert(done);
}

static lie_region_result run_call(lie_model *model, const lie_region_api *api, lie_region_call call,
    lie_expert_view view) {
    static const uint32_t slots[] = {0, 1, 2, 3, 4, 5};
    uint64_t id = 0;
    assert(api->begin(model, &call, &id, NULL) == LIE_OK && id);
    for (;;) {
        lie_region_region r;
        assert(api->next(model, id, &r, NULL) == LIE_OK);
        if (r.complete)
            break;
        for (uint32_t start = 0;;) {
            view.count = r.count - start < 6u ? r.count - start : 6u;
            view.slots = slots;
            lie_error error = {0};
            const lie_status submitted = api->submit(model, id, r.serial, start, view.count,
                                                     view.count ? &view : NULL, &error);
            if (submitted != LIE_OK)
                fprintf(stderr, "DeepSeek fixture submit %ju/%u: %s\n",
                        (uintmax_t)r.serial, start, error.message);
            assert(submitted == LIE_OK);
            assert(api->advance(model, id, r.serial, start, view.count, NULL) == LIE_INVALID);
            poll_window(model, api, id, r.serial, start);
            assert(api->advance(model, id, r.serial, start, view.count, NULL) == LIE_OK);
            start += view.count;
            if (start == r.count)
                break;
        }
    }
    lie_region_result result;
    assert(api->finish(model, id, &result, NULL) == LIE_OK && result.status == LIE_OK && result.rows == 1u);
    assert(api->release(model, id, NULL) == LIE_OK);
    return result;
}

void test_deepseek41_native_provider(const char *path) {
    lie_model_load_options load = {
        .model = {LIE_EXECUTOR_ABI, sizeof(load), 160u, 128u, LIE_ROPE_NATIVE},
        .abi_version = LIE_MODEL_LOAD_ABI, .struct_bytes = sizeof(load), .core_managed_weights = 1u
    };
    lie_model *model = NULL;
    lie_error e = {0};
    assert(lie_backend_region_execution_supported() == 1);
    assert(lie_backend_open_batch(path, &load.model, 2u, &model, &e) == LIE_UNSUPPORTED && !model);
    assert(lie_backend_open_batch(path, &load.model, 1u, &model, &e) == LIE_OK && model && !allocations);
    lie_model_info info;
    assert(lie_model_get_info(model, &info, &e) == LIE_OK && info.context_tokens == 160u &&
           info.prefill_capacity == 128u && info.native_batch_capacity == 1u);
    lie_region_api api = {.abi_version = LIE_REGION_EXECUTION_ABI, .struct_bytes = sizeof(api)};
    lie_region_resources resources = {.abi_version = LIE_REGION_EXECUTION_ABI, .struct_bytes = sizeof(resources)};
    assert(lie_model_region_execution(model, &api, &resources, &e) == LIE_OK);
    lie_expert_view view = {.part_count = resources.part_count, .model_domain = resources.model_domain};
    const lie_expert_cache_backend *b = &resources.memory;
    void *staging[2] = {0};
    for (unsigned i = 0; i < resources.part_count; ++i) {
        view.stride[i] = (resources.catalogue[0].part[i].bytes + 255u) & ~UINT64_C(255);
        assert(b->allocate(b->context, 6u * view.stride[i], 0u, view.parts + i, &e) == LIE_OK);
    }
    for (unsigned i = 0; i < 2u; ++i)
        assert(b->allocate(b->context, 64u, 1u, staging + i, &e) == LIE_OK);
    assert(api.admit(model, &e) == LIE_OK);
    lie_sequence *s = NULL, *peer = NULL;
    assert(lie_sequence_create(model, &s, &e) == LIE_OK);
    assert(lie_sequence_create(model, &peer, &e) == LIE_RESOURCE_LIMIT && !peer);

    const lie_logit_bias bias = {.token = 'x', .bias = 3.0};
    lie_generation_options generation = {
        .abi_version = LIE_GENERATION_ABI, .struct_bytes = sizeof(generation), .top_p = 1.0, .seed = 7,
        .frequency_penalty = 2.0, .logit_bias = &bias, .logit_bias_count = 1u
    };
    assert(lie_sequence_configure(s, &generation, &e) == LIE_OK);
    const int32_t prompt[] = {'a', 'b', 'c'};
    forwards = enqueues = batched_engram = route_readbacks = 0;
    next_logit = 'x';
    lie_region_call prefill = {.phase = LIE_REGION_PREFILL, .rows = 1u, .sequences = {s}, .prefix = prompt, .prefix_count = 2u};
    assert(run_call(model, &api, prefill, view).position == 2u);
    assert(batched_engram == LIE_DEEPSEEK41_ENGRAM_COUNT);
    prefill.prefix_count = 3u;
    assert(run_call(model, &api, prefill, view).position == 3u && forwards == 2u);
    assert(run_call(model, &api, prefill, view).position == 3u && forwards == 2u);

    const lie_region_call decode = {.phase = LIE_REGION_DECODE, .rows = 1u, .sequences = {s}};
    int32_t eos = -1;
    const char eos_text[] = "<｜end▁of▁sentence｜>";
    uint32_t stop = 0;
    /* This fixture owns the physical token directory: BOS follows bytes, then EOS. */
    eos = 257;
    char piece[64];
    size_t piece_size = 0;
    assert(lie_model_token_text(model, eos, piece, sizeof(piece), &piece_size, &e) == LIE_OK);
    assert(piece_size == sizeof(eos_text) - 1u && !memcmp(piece, eos_text, piece_size));
    assert(lie_model_token_is_stop(model, eos, &stop, &e) == LIE_OK && stop == 1u);
    next_logit = eos;
    lie_decode_result word = run_call(model, &api, decode, view).decode[0].result;
    assert(word.emitted == 1u && word.token == 'x' && word.position == 4u && !word.stop);
    word = run_call(model, &api, decode, view).decode[0].result;
    assert(!word.emitted && word.stop && word.position == 4u && forwards == 3u);
    int32_t terminal = -1;
    assert(lie_sequence_terminal_token(s, &terminal, &e) == LIE_OK && terminal == eos);
    assert(lie_sequence_resume_after_terminal(s, 4u, &e) == LIE_OK);
    assert(lie_sequence_force_next_token(s, 'y', &e) == LIE_OK);
    word = run_call(model, &api, decode, view).decode[0].result;
    assert(word.emitted == 1u && word.token == 'y' && word.position == 5u && forwards == 4u);

    const int32_t retained[] = {'a', 'b', 'c', 'x', 'y'};
    assert(lie_sequence_live_begin(s, retained, 4u, &e) == LIE_BACKEND_FAILED);
    float *scores = malloc(LIE_DEEPSEEK41_VOCABULARY * sizeof(*scores));
    assert(scores);
    size_t required = 0;
    assert(lie_sequence_sampling_logits(s, scores, LIE_DEEPSEEK41_VOCABULARY, &required, &e) == LIE_OK);
    assert(scores['x'] == 1.0f && scores[eos] == 42.0f);
    assert(lie_sequence_live_begin(s, retained, 5u, &e) == LIE_OK);
    generation.logit_bias = NULL;
    generation.logit_bias_count = 0u;
    assert(lie_sequence_configure(s, &generation, &e) == LIE_OK);
    assert(lie_sequence_sampling_logits(s, scores, LIE_DEEPSEEK41_VOCABULARY, &required, &e) == LIE_OK);
    assert(scores['x'] == 0.0f && scores[eos] == 42.0f);
    free(scores);
    prefill.prefix = retained;
    prefill.prefix_count = 5u;
    assert(run_call(model, &api, prefill, view).position == 5u && forwards == 4u);
    assert(lie_sequence_configure(s, &generation, &e) == LIE_INVALID);

    assert(lie_sequence_force_next_token(s, 'z', &e) == LIE_OK);
    uint64_t id = 0;
    lie_region_region r;
    assert(api.begin(model, &decode, &id, &e) == LIE_OK);
    assert(api.next(model, id, &r, &e) == LIE_OK);
    assert(api.submit(model, id, r.serial, 0u, 0u, NULL, &e) == LIE_OK);
    poll_window(model, &api, id, r.serial, 0u);
    assert(api.advance(model, id, r.serial, 0u, 0u, &e) == LIE_OK);
    assert(api.next(model, id, &r, &e) == LIE_OK);
    assert(api.submit(model, id, r.serial, 0u, 0u, NULL, &e) == LIE_OK);
    assert(lie_sequence_close(&s, &e) == LIE_INVALID && s);
    lie_sequence_cancel(s);
    assert(api.cancel(model, id, &e) == LIE_OK);
    poll_window(model, &api, id, r.serial, 0u);
    assert(api.advance(model, id, r.serial, 0u, 0u, &e) == LIE_CANCELLED);
    assert(api.release(model, id, &e) == LIE_OK && forwards == 4u);
    assert(lie_sequence_live_check(s, retained, 5u, &e) == LIE_CANCELLED);
    assert(lie_sequence_logits(s, NULL, 0, &required, &e) == LIE_INVALID);
    assert(lie_sequence_close(&s, &e) == LIE_OK && !s);

    /* Cross the 128-row raw ring with an odd compressed-cache frontier.
     * The first chunk also requires multiple index and expert windows. */
    assert(lie_sequence_create(model, &s, &e) == LIE_OK);
    int32_t wrap[142];
    for (size_t i = 0; i < sizeof(wrap) / sizeof(*wrap); ++i)
        wrap[i] = prompt[i % (sizeof(prompt) / sizeof(*prompt))];
    prefill.sequences[0] = s;
    prefill.prefix = wrap;
    prefill.prefix_count = 127u;
    const unsigned before_routes = route_readbacks, before_engram = batched_engram;
    assert(run_call(model, &api, prefill, view).position == 127u);
    prefill.prefix_count = sizeof(wrap) / sizeof(*wrap);
    assert(run_call(model, &api, prefill, view).position == prefill.prefix_count);
    assert(route_readbacks - before_routes == 2u * LIE_DEEPSEEK41_LAYERS);
    assert(batched_engram - before_engram == 2u * LIE_DEEPSEEK41_ENGRAM_COUNT);
    assert(lie_sequence_close(&s, &e) == LIE_OK && !s);

    assert(api.drain(model, &e) == LIE_OK);
    for (unsigned i = 0; i < 2u; ++i)
        assert(b->release(b->context, staging[i], 1u, &e) == LIE_OK);
    for (unsigned i = 0; i < resources.part_count; ++i)
        assert(b->release(b->context, view.parts[i], 0u, &e) == LIE_OK);
    assert(lie_model_close(&model, &e) == LIE_OK && !model);
    assert(!allocations && !streams && !events && !handles);
}

static void wait_notice(lie_core *core) {
    struct pollfd p = {lie_core_fd(core), POLLIN, 0};
    assert(poll(&p, 1, 3000) > 0 && (p.revents & POLLIN));
    lie_core_drain(core);
}

static void run_core_request(lie_core *core, const int32_t *tokens, size_t count,
                             unsigned cached, unsigned prefill) {
    lie_core_request request;
    lie_core_request_init(&request);
    request.kind = LIE_INPUT_TOKENS;
    request.tokens = tokens;
    request.token_count = count;
    request.max_tokens = 1u;
    lie_job *job = NULL;
    assert(lie_core_submit(core, &request, &job) == 0 && job);
    lie_job_info info;
    lie_job_snapshot(job, &info);
    for (unsigned attempt = 0; !info.retired && attempt < 20u; ++attempt) {
        wait_notice(core);
        lie_job_snapshot(job, &info);
    }
    if (info.finish != LIE_FINISH_LENGTH || info.live_cached_tokens != cached ||
        info.prefill_tokens != prefill)
        fprintf(stderr, "DeepSeek core request expected cached=%u prefill=%u, got cached=%u prefill=%u: %s\n",
                cached, prefill, info.live_cached_tokens, info.prefill_tokens, info.error);
    assert(info.retired && info.finish == LIE_FINISH_LENGTH);
    assert(info.live_cached_tokens == cached && info.prefill_tokens == prefill);
    int32_t id = -1;
    size_t emitted = 0;
    assert(lie_job_output_tokens(job, &id, 1u, &emitted) == LIE_OK && emitted == 1u && id == 'x');
    lie_job_release(job);
}

void test_deepseek41_shared_core(const char *path) {
    auto_complete = true;
    next_logit = 'x';
    forwards = enqueues = batched_engram = route_readbacks = 0;
    lie_core_options options;
    lie_core_options_init(&options);
    options.model_path = path;
    options.context = 128u;
    options.chunk = 4u;
    options.prefix_cache_bytes = 0u;
    assert(lie_expert_stream_option(&options.expert_stream, "--ssd-streaming", NULL, NULL) == LIE_OK);
    assert(lie_expert_stream_option(&options.expert_stream, "--ssd-streaming-cold", NULL, NULL) == LIE_OK);
    assert(lie_expert_stream_option(&options.expert_stream, "--ssd-streaming-cache-experts", "6", NULL) == LIE_OK);
    lie_core *core = lie_core_create(&options);
    assert(core);
    lie_core_info state;
    lie_core_snapshot(core, &state);
    while (state.state == LIE_LOADING) {
        wait_notice(core);
        lie_core_snapshot(core, &state);
    }
    if (state.state != LIE_READY)
        fprintf(stderr, "DeepSeek core startup: %s\n", state.error);
    assert(state.state == LIE_READY && state.model.vocab_tokens == LIE_DEEPSEEK41_VOCABULARY);

    const int32_t prompt[] = {'a', 'b', 'c'};
    const int32_t append[] = {'a', 'b', 'c', 'x', 'd'};
    const int32_t exact[] = {'a', 'b', 'c', 'x', 'd', 'x'};
    const int32_t distinct[] = {'a', 'b', 'z'};
    run_core_request(core, prompt, 3u, 0u, 3u);
    run_core_request(core, append, 5u, 4u, 1u);
    run_core_request(core, exact, 6u, 6u, 0u);
    run_core_request(core, distinct, 3u, 0u, 3u);
    lie_core_expert_stream_info stream;
    lie_core_expert_stream_info_init(&stream);
    assert(lie_core_expert_stream_snapshot(core, &stream, NULL) == LIE_OK && stream.available &&
           stream.calls_finished[0] == 3u && stream.calls_finished[1] == 4u &&
           stream.cache_slots == 6u && stream.read_bytes && stream.transfer_bytes);
    lie_core_stop(core);
    lie_core_snapshot(core, &state);
    while (state.state != LIE_STOPPED) {
        wait_notice(core);
        lie_core_snapshot(core, &state);
    }
    lie_core_destroy(core);
    assert(forwards == 7u && batched_engram == 2u * LIE_DEEPSEEK41_ENGRAM_COUNT &&
           route_readbacks == 7u * LIE_DEEPSEEK41_LAYERS &&
           !allocations && !streams && !events && !handles);
    auto_complete = false;
}
