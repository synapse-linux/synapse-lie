/* SPDX-License-Identifier: MIT */
#include "cuda_q8_shared_pair.h"
#include <assert.h>
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { M = LIE_Q8_SHARED_PAIR_M, N = LIE_Q8_SHARED_PAIR_N, K = LIE_Q8_SHARED_PAIR_K };

static lie_cuda_span device(size_t bytes) {
    lie_cuda_span result = {.bytes = bytes};
    assert(cudaMalloc(&result.data, bytes) == cudaSuccess);
    return result;
}

static uint16_t bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return (uint16_t)((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
}

static float from_bf16(uint16_t word) {
    const uint32_t bits = (uint32_t)word << 16u;
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

static unsigned position(unsigned n, unsigned entry) {
    return (73u * n + 997u * entry) % K;
}

/* Two exact sparse contributions per row. Use distinct positions, signs,
 * FP16 block scales and Q8 reconstruction rounding in both weight matrices. */
static void make_weights(uint8_t *raw, uint16_t *reference, unsigned base) {
    const uint16_t half_scales[] = {0x3c01u, 0x3800u, 0x3555u, 0xb800u};
    const float scales[] = {0x1.004p0f, 0.5f, 0x1.554p-2f, -0.5f};
    for (unsigned row = 0; row < N; ++row) {
        for (unsigned entry = 0; entry < 2; ++entry) {
            const unsigned col = position(base + row, entry);
            const unsigned which = (base + row + entry) % 4u;
            const int8_t code = (int8_t)((int)((base + row + entry * 5u) % 15u) - 7);
            uint8_t *block = raw + ((size_t)row * (K / 32u) + col / 32u) * 34u;
            memcpy(block, &half_scales[which], sizeof(half_scales[which]));
            memcpy(block + 2u + col % 32u, &code, sizeof(code));
            reference[(base + row) * K + col] = bf16(scales[which] * (float)code);
            if (signbit(scales[which])) {
                /* IEEE negative zero is retained by Q8 decode in this block. */
                const unsigned start = col - col % 32u;
                for (unsigned lane = 0; lane < 32u; ++lane)
                    if (start + lane != col) reference[(base + row) * K + start + lane] = 0x8000u;
            }
        }
    }
}

static void expect_refusals(const lie_cuda_q8_shared_pair_args *a, lie_error *error) {
    lie_cuda_q8_shared_pair_args invalid = *a;
    --invalid.workspace.bytes;
    assert(lie_cuda_q8_shared_pair_enqueue(&invalid, error) == LIE_INVALID);
    invalid = *a;
    invalid.logits.data = invalid.input.data;
    assert(lie_cuda_q8_shared_pair_enqueue(&invalid, error) == LIE_INVALID);
    invalid = *a;
    invalid.activation.data = (char *)a->input.data + 32u;
    assert(lie_cuda_q8_shared_pair_enqueue(&invalid, error) == LIE_INVALID);
    invalid = *a;
    invalid.input.data = (char *)a->input.data + sizeof(uint16_t);
    assert(lie_cuda_q8_shared_pair_enqueue(&invalid, error) == LIE_INVALID);
    invalid = *a;
    invalid.guard = (lie_cuda_span){.bytes = 4u};
    assert(lie_cuda_q8_shared_pair_enqueue(&invalid, error) == LIE_INVALID);
    invalid = *a;
    invalid.swiglu_limit = INFINITY;
    assert(lie_cuda_q8_shared_pair_enqueue(&invalid, error) == LIE_INVALID);
}

static void check_numbers(const uint16_t *x, const uint16_t *weights, const float *logits,
    const uint16_t *activation, float limit) {
    for (unsigned m = 0; m < M; ++m) {
        const uint16_t *row = x + m * K;
        const float *result = logits + m * (2u * N);
        for (unsigned n = 0; n < 2u * N; ++n) {
            float expected = 0.f;
            for (unsigned entry = 0; entry < 2; ++entry) {
                const unsigned col = position(n, entry);
                expected += from_bf16(row[col]) * from_bf16(weights[n * K + col]);
            }
            assert(result[n] == expected);
        }
        for (unsigned n = 0; n < N; ++n) {
            const float g = fminf(from_bf16(bf16(result[n])), limit);
            const float u = fminf(fmaxf(from_bf16(bf16(result[n + N])), -limit), limit);
            const uint16_t want = bf16(from_bf16(bf16(g / (1.f + expf(-g)))) * u);
            const uint16_t actual = activation[m * N + n];
            /* expf implementations may round on opposite sides of a tie. */
            assert(from_bf16(actual) == from_bf16(want) ||
                ((actual >> 15u) == (want >> 15u) && abs((int)actual - (int)want) <= 1));
        }
    }
}

int main(void) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    const size_t raw_bytes = LIE_Q8_SHARED_PAIR_RAW_BYTES;
    const size_t packed_bytes = LIE_Q8_SHARED_PAIR_OPERAND_BYTES;
    const size_t input_bytes = LIE_Q8_SHARED_PAIR_INPUT_BYTES;
    const size_t logit_bytes = LIE_Q8_SHARED_PAIR_LOGIT_BYTES;
    const size_t result_bytes = LIE_Q8_SHARED_PAIR_OUTPUT_BYTES;
    uint8_t *raw = calloc(2u, raw_bytes);
    uint16_t *reference = calloc(1u, packed_bytes), *packed = malloc(packed_bytes);
    uint16_t *input = malloc(input_bytes), *direct = malloc(result_bytes), *staged = malloc(result_bytes);
    float *direct_logits = malloc(logit_bytes), *staged_logits = malloc(logit_bytes);
    assert(raw && reference && packed && input && direct && staged && direct_logits && staged_logits);
    make_weights(raw, reference, 0u);
    make_weights(raw + raw_bytes, reference, N);
    for (unsigned m = 0; m < M; ++m)
        for (unsigned k = 0; k < K; ++k)
            input[m * K + k] = bf16((float)((int)((m * 17u + k * 13u) % 31u) - 15) * 0.125f);

    cudaStream_t stream = NULL;
    assert(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
    const lie_cuda_span gate = device(raw_bytes), up = device(raw_bytes);
    const lie_cuda_span dinput = device(input_bytes + 256u), doutput = device(result_bytes + 256u);
    const lie_cuda_span scratch_input = device(input_bytes), scratch_output = device(result_bytes);
    const lie_cuda_span scratch_logits = device(logit_bytes);
    lie_cuda_q8_shared_pair_args a = {.stream = stream, .operands = device(packed_bytes),
        .input = {(char *)dinput.data + 256u, input_bytes}, .logits = device(logit_bytes),
        .activation = {(char *)doutput.data + 256u, result_bytes},
        .workspace = device(LIE_Q8_SHARED_PAIR_WORKSPACE_BYTES), .guard = device(4u), .swiglu_limit = 2.5f};
    lie_error error = {0};
    assert(lie_cuda_q8_shared_pair_enqueue(NULL, &error) == LIE_INVALID);
    assert(lie_cuda_q8_shared_pair_handle_create(&a.handle, &error) == LIE_OK);
    expect_refusals(&a, &error);
    assert(lie_cuda_q8_shared_pair_prepare(gate, gate, a.operands, stream, &error) == LIE_INVALID);
    assert(lie_cuda_q8_shared_pair_prepare(gate, (lie_cuda_span){up.data, raw_bytes - 1u},
        a.operands, stream, &error) == LIE_INVALID);
    assert(cudaMemcpyAsync(gate.data, raw, raw_bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess);
    assert(cudaMemcpyAsync(up.data, raw + raw_bytes, raw_bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess);
    assert(lie_cuda_q8_shared_pair_prepare(gate, up, a.operands, stream, &error) == LIE_OK);
    assert(cudaMemcpyAsync(packed, a.operands.data, packed_bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
    assert(cudaMemcpyAsync(a.input.data, input, input_bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess);
    assert(cudaMemsetAsync(a.guard.data, 0, (size_t)a.guard.bytes, stream) == cudaSuccess);
    assert(cudaStreamSynchronize(stream) == cudaSuccess);
    assert(memcmp(reference, packed, packed_bytes) == 0);

    /* Archived schedule: explicit copies around identical ordered arithmetic. */
    lie_cuda_q8_shared_pair_args b = a;
    b.input = scratch_input;
    b.activation = scratch_output;
    b.logits = scratch_logits;
    assert(cudaMemcpyAsync(b.input.data, a.input.data, input_bytes, cudaMemcpyDeviceToDevice, stream) == cudaSuccess);
    assert(lie_cuda_q8_shared_pair_enqueue(&b, &error) == LIE_OK);
    assert(cudaMemcpyAsync(a.activation.data, b.activation.data, result_bytes, cudaMemcpyDeviceToDevice, stream) == cudaSuccess);
    assert(cudaMemcpyAsync(staged, a.activation.data, result_bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
    assert(cudaMemcpyAsync(staged_logits, b.logits.data, logit_bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
    assert(cudaStreamSynchronize(stream) == cudaSuccess);

    cudaGraph_t graph = NULL;
    cudaGraphExec_t executable = NULL;
    assert(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
    assert(lie_cuda_q8_shared_pair_enqueue(&a, &error) == LIE_OK);
    assert(cudaStreamEndCapture(stream, &graph) == cudaSuccess);
    size_t count = 0;
    cudaGraphNode_t nodes[64];
    assert(cudaGraphGetNodes(graph, NULL, &count) == cudaSuccess && count >= 2u && count <= 64u);
    assert(cudaGraphGetNodes(graph, nodes, &count) == cudaSuccess);
    for (size_t i = 0; i < count; ++i) {
        enum cudaGraphNodeType type;
        assert(cudaGraphNodeGetType(nodes[i], &type) == cudaSuccess && type == cudaGraphNodeTypeKernel);
    }
    assert(cudaGraphInstantiate(&executable, graph, 0) == cudaSuccess);
    assert(cudaGraphLaunch(executable, stream) == cudaSuccess);
    assert(cudaMemcpyAsync(direct, a.activation.data, result_bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
    assert(cudaMemcpyAsync(direct_logits, a.logits.data, logit_bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
    assert(cudaStreamSynchronize(stream) == cudaSuccess);
    assert(memcmp(staged, direct, result_bytes) == 0);
    assert(memcmp(staged_logits, direct_logits, logit_bytes) == 0);
    check_numbers(input, reference, direct_logits, direct, a.swiglu_limit);

    assert(cudaMemsetAsync(a.guard.data, 1, (size_t)a.guard.bytes, stream) == cudaSuccess);
    assert(cudaMemsetAsync(a.activation.data, 0x7d, result_bytes, stream) == cudaSuccess);
    assert(cudaGraphLaunch(executable, stream) == cudaSuccess);
    assert(cudaMemcpyAsync(direct, a.activation.data, result_bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
    assert(cudaStreamSynchronize(stream) == cudaSuccess);
    for (size_t i = 0; i < result_bytes / sizeof(*direct); ++i) assert(direct[i] == 0x7d7du);
    assert(cudaMemsetAsync(a.guard.data, 0, (size_t)a.guard.bytes, stream) == cudaSuccess);
    assert(cudaGraphLaunch(executable, stream) == cudaSuccess);
    assert(cudaMemcpyAsync(direct, a.activation.data, result_bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
    assert(cudaStreamSynchronize(stream) == cudaSuccess);
    assert(memcmp(staged, direct, result_bytes) == 0);

    assert(cudaGraphExecDestroy(executable) == cudaSuccess);
    assert(cudaGraphDestroy(graph) == cudaSuccess);
    assert(lie_cuda_q8_shared_pair_handle_close(&a.handle, &error) == LIE_OK && !a.handle);
    assert(lie_cuda_q8_shared_pair_handle_close(&a.handle, &error) == LIE_OK);
    assert(cudaStreamDestroy(stream) == cudaSuccess);
    const lie_cuda_span allocations[] = {gate, up, dinput, doutput, scratch_input, scratch_output,
        scratch_logits, a.operands, a.logits, a.workspace, a.guard};
    for (size_t i = 0; i < sizeof(allocations) / sizeof(*allocations); ++i)
        assert(cudaFree(allocations[i].data) == cudaSuccess);
    free(staged_logits);
    free(direct_logits);
    free(staged);
    free(direct);
    free(input);
    free(packed);
    free(reference);
    free(raw);
    printf("Spark Q8 shared pair: %zu packed words, %zu logits and %zu activations match; "
           "%zu kernel-only graph nodes; sticky guard, replay and nine refusal checks pass\n",
        packed_bytes / sizeof(uint16_t), logit_bytes / sizeof(float), result_bytes / sizeof(uint16_t), count);
    return 0;
}
