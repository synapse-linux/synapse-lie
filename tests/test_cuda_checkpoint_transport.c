/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include "cuda_qwen_state_internal.h"
#include "host_write_prefault.h"
#include "lie/cuda_qwen_checkpoint.h"
#include <assert.h>
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct operation { void *destination; const void *source; size_t bytes; };
struct test_stream {
    struct operation pending[LIE_STATE_MAX_SECTIONS];
    size_t count;
};
static struct test_stream stream;
static size_t serial_calls, batch_calls, drain_calls, fail_serial;
static size_t prefault_calls;
static int device_minor = 1;
static bool fail_batch;
enum { INJECTED_ERROR = 77 };

cudaError_t cudaGetDevice(int *device) {
    *device = 0;
    return cudaSuccess;
}
cudaError_t cudaGetDeviceProperties(struct cudaDeviceProp *properties, int device) {
    assert(device == 0);
    *properties = (struct cudaDeviceProp){ .major = 12, .minor = device_minor };
    return cudaSuccess;
}
lie_status lie_host_write_prefault_if_cold(void *payload, size_t bytes,
    const void *copy_span, size_t copy_bytes, lie_host_prefault_result *result, lie_error *error) {
    (void)result;
    (void)error;
    assert(!stream.count && payload && bytes && copy_span && copy_bytes);
    ++prefault_calls;
    return LIE_OK;
}
const char *cudaGetErrorString(cudaError_t error) {
    assert(error == INJECTED_ERROR);
    return "injected enqueue failure";
}
static void enqueue(cudaStream_t target, void *destination, const void *source, size_t bytes) {
    assert(target == &stream && target->count < LIE_STATE_MAX_SECTIONS);
    target->pending[target->count++] = (struct operation){ destination, source, bytes };
}
cudaError_t cudaMemcpyAsync(void *destination, const void *source, size_t bytes,
                            int kind, cudaStream_t target) {
    assert(kind == cudaMemcpyHostToDevice || kind == cudaMemcpyDeviceToHost);
    if (++serial_calls == fail_serial) return INJECTED_ERROR;
    enqueue(target, destination, source, bytes);
    return cudaSuccess;
}
cudaError_t cudaMemcpyBatchAsync(void *const *destinations, const void *const *sources,
    const size_t *sizes, size_t copies, struct cudaMemcpyAttributes *attributes,
    size_t *first, size_t groups, cudaStream_t target) {
    assert(groups == 1 && *first == 0 && attributes->srcAccessOrder == cudaMemcpySrcAccessOrderStream);
    ++batch_calls;
    for (size_t i = copies; i > 0; --i) {
        enqueue(target, destinations[i - 1], sources[i - 1], sizes[i - 1]);
        if (fail_batch) return INJECTED_ERROR;
    }
    return cudaSuccess;
}
cudaError_t cudaStreamSynchronize(cudaStream_t target) {
    assert(target == &stream);
    for (size_t i = 0; i < target->count; ++i) {
        const struct operation *copy = &target->pending[i];
        memcpy(copy->destination, copy->source, copy->bytes);
    }
    target->count = 0;
    ++drain_calls;
    return cudaSuccess;
}

int main(void) {
    const uint32_t frontier = 32768;
    enum { layers = 3, components_per_layer = 6 };
    lie_cuda_qwen_state state = {
        .options = { .capacity = frontier, .max_rows = 2048, .kv_bits = 8 },
        .config = { .layers = layers, .layer_types = {
            LIE_QWEN_ATTENTION, LIE_QWEN_ATTENTION, LIE_QWEN_ATTENTION } },
        .owner = pthread_self(), .stream = &stream,
        .status = { .phase = LIE_QWEN_STATE_IDLE, .position = frontier },
    };
    lie_state_layout layout = {
        .abi_version = LIE_STATE_ABI, .representation_version = LIE_CUDA_QWEN_CHECKPOINT_VERSION,
        .domain = 73, .token_count = frontier, .context_tokens = frontier,
        .prefill_chunk = 2048, .format = LIE_STATE_ALIGNED,
    };
    uint64_t tokens = frontier, logits = 7, scope = 32, bytes;
    assert(lie_state_add(&layout, LIE_STATE_TOKENS, 0, LIE_STATE_I32, 1, &tokens));
    assert(lie_state_add(&layout, LIE_STATE_LOGITS, 0, LIE_STATE_F32, 1, &logits));
    assert(lie_state_add(&layout, LIE_STATE_CACHE_SCOPE, 0, LIE_STATE_U8, 1, &scope));
    lie_error error = {0};
    assert(lie_cuda_qwen_checkpoint_extend(&layout, &state.config, 8, &error) == LIE_OK);
    assert(lie_state_validate(&layout, &bytes) && bytes >= UINT64_C(128) * 1024 * 1024);
    unsigned char *payload = calloc(1, bytes);
    unsigned char *reference = calloc(1, bytes);
    assert(payload && reference);
    const uint32_t roles[components_per_layer] = { LIE_STATE_K, LIE_STATE_V, LIE_STATE_INDEX,
        LIE_STATE_MODEL_COMPONENT + 1, LIE_STATE_MODEL_COMPONENT + 2, LIE_STATE_MODEL_COMPONENT + 3 };
    void *allocations[layers * components_per_layer];
    const size_t components = sizeof(allocations) / sizeof(*allocations);
    for (size_t layer_index = 0; layer_index < layers; ++layer_index) {
        lie_cuda_qwen_layer_state *layer = &state.layer[layer_index];
        lie_cuda_span *spans[components_per_layer] = { &layer->k, &layer->v, &layer->index_keys,
            &layer->k_scales, &layer->v_scales, &layer->pooled };
        for (size_t i = 0; i < components_per_layer; ++i) {
            const lie_state_section *section = NULL;
            for (size_t j = 0; j < layout.section_count; ++j) {
                const lie_state_section *part = &layout.sections[j];
                if (part->layer == layer_index && part->role == roles[i]) section = part;
            }
            assert(section);
            size_t allocation = layer_index * components_per_layer + i;
            allocations[allocation] = malloc(section->bytes);
            assert(allocations[allocation]);
            *spans[i] = (lie_cuda_span){ allocations[allocation], section->bytes };
            memset(spans[i]->data, (int)allocation + 1, section->bytes);
        }
    }
    --state.layer[layers - 1].pooled.bytes;
    assert(!setenv("LIE_DIAG_SPARK_CHECKPOINT_CAPTURE", "serial", 1));
    assert(lie_cuda_qwen_checkpoint_read(&state, &layout, reference, bytes, &error) == LIE_INVALID);
    assert(!serial_calls && !batch_calls && !drain_calls && !stream.count);
    ++state.layer[layers - 1].pooled.bytes;
    assert(lie_cuda_qwen_checkpoint_read_q2_c1(&state, &layout, reference, bytes, &error) == LIE_OK);
    assert(serial_calls == components && !batch_calls && drain_calls == 1 && !prefault_calls);
    assert(!unsetenv("LIE_DIAG_SPARK_CHECKPOINT_CAPTURE"));
    assert(lie_cuda_qwen_checkpoint_read(&state, &layout, payload, bytes, &error) == LIE_OK);
    assert(!prefault_calls && !memcmp(reference, payload, bytes));
    device_minor = 0;
    assert(lie_cuda_qwen_checkpoint_read_q2_c1(&state, &layout, payload, bytes, &error) == LIE_OK);
    assert(!prefault_calls && !memcmp(reference, payload, bytes));
    device_minor = 1;
    assert(lie_cuda_qwen_checkpoint_read_q2_c1(&state, &layout, payload, bytes, &error) == LIE_OK);
    assert(prefault_calls == 1 && !memcmp(reference, payload, bytes));
    assert(serial_calls == 4 * components && !batch_calls && drain_calls == 4);
    assert(!setenv("LIE_DIAG_SPARK_CHECKPOINT_CAPTURE", "batch", 1));
    assert(lie_cuda_qwen_checkpoint_read(&state, &layout, payload, bytes, &error) == LIE_OK);
    assert(!memcmp(reference, payload, bytes));
#if CUDART_VERSION >= 13030
    assert(batch_calls == 1 && serial_calls == 4 * components && drain_calls == 5);
    fail_batch = true;
    assert(lie_cuda_qwen_checkpoint_read(&state, &layout, payload, bytes, &error) == LIE_BACKEND_FAILED);
    assert(batch_calls == 2 && serial_calls == 4 * components && drain_calls == 6 && !stream.count);
    assert(state.status.phase == LIE_QWEN_STATE_FAILED && strstr(error.message, "injected enqueue failure"));
#else
    assert(!batch_calls && serial_calls == 5 * components && drain_calls == 5);
#endif
    state.status.phase = LIE_QWEN_STATE_IDLE;
    state.status.position = 0;
    state.history[0] = 123;
    fail_serial = serial_calls + 2;
    const size_t previous_drains = drain_calls;
    assert(lie_cuda_qwen_checkpoint_write(&state, &layout, payload, bytes, &error) == LIE_BACKEND_FAILED);
    assert(serial_calls == fail_serial && drain_calls == previous_drains + 1 && !stream.count);
    assert(state.status.phase == LIE_QWEN_STATE_FAILED && !state.status.position && state.history[0] == 123);
    assert(prefault_calls == 1);
    for (size_t i = 0; i < components; ++i) free(allocations[i]);
    free(reference);
    free(payload);
    puts("Checkpoint capture byte parity and partial enqueue drain: PASS (HOST ONLY)");
    return 0;
}
