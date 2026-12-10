/* SPDX-License-Identifier: MIT */
/* Synthetic exact-output comparison against the same-build raw Q8 GEMM. */
#include "cuda_spark_q8_qsa_prefill.h"
#include <assert.h>
#include <cuda_runtime_api.h>
#include <stdlib.h>
#include <string.h>

static void *allocate(size_t bytes) {
    void *result = NULL;
    assert(cudaMalloc(&result, bytes) == cudaSuccess);
    return result;
}

int main(void) {
    const unsigned m = LIE_SPARK_QSA_M, n = LIE_SPARK_QSA_N, k = LIE_SPARK_QSA_K;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    const size_t xb = (size_t)m * k * 2, wb = (size_t)n * (k / 32) * 34;
    const size_t elements = (size_t)m * n, yb = elements * 2;
    unsigned char *weights = malloc(wb);
    uint16_t *input = malloc(xb), *expected = malloc(yb), *actual = malloc(yb);
    assert(weights && input && expected && actual);
    for (unsigned row = 0; row < m; ++row) {
        for (unsigned col = 0; col < k; ++col) {
            const unsigned h = row * 104729u + col * 701u;
            input[(size_t)row * k + col] = (uint16_t)(0x3e00u | (h % 192u) | ((h >> 4) & 0x8000u));
        }
    }
    for (unsigned row = 0; row < n; ++row) {
        for (unsigned group = 0; group < k / 32; ++group) {
            unsigned char *block = weights + ((size_t)row * (k / 32) + group) * 34;
            const uint16_t scale = (uint16_t)(0x2800u | ((row * 59u + group * 7u) % 2048u));
            memcpy(block, &scale, sizeof(scale));
            for (unsigned i = 0; i < 32; ++i) {
                const int code = (int)((row * 11u + group * 101u + i * 7u) % 256u) - 128;
                block[i + 2] = (unsigned char)code;
            }
        }
    }
    cudaStream_t stream = NULL;
    assert(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
    lie_cuda_q8_0_pack_sizes packed;
    assert(lie_cuda_q8_0_pack_plan(n, k, &packed, NULL) == LIE_OK);
    void *buffers[] = {allocate(xb), allocate(wb), allocate(yb + 64),
        allocate(packed.code_bytes), allocate(packed.scale_bytes)};
    lie_cuda_q8_0_mm_args a = {
        .abi_version = LIE_CUDA_Q8_0_MM_ABI, .struct_bytes = sizeof(a),
        .m = m, .n = n, .k = k, .input_stride = k, .mode = LIE_CUDA_QMM_PREFILL,
        .stream = stream, .x = {buffers[0], xb}, .weights = {buffers[1], wb},
        .output = {(unsigned char *)buffers[2] + 32, yb}
    };
    const lie_cuda_span codes = {buffers[3], packed.code_bytes};
    const lie_cuda_span scales = {buffers[4], packed.scale_bytes};
    assert(cudaMemcpyAsync(a.x.data, input, xb, cudaMemcpyHostToDevice, stream) == cudaSuccess);
    assert(cudaMemcpyAsync(a.weights.data, weights, wb, cudaMemcpyHostToDevice, stream) == cudaSuccess);
    assert(lie_cuda_q8_0_pack_enqueue(a.weights, n, k, codes, scales, stream, NULL) == LIE_OK);
    assert(lie_cuda_q8_0_mm_enqueue(&a, NULL) == LIE_OK);
    assert(cudaMemcpyAsync(expected, a.output.data, yb, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
    assert(cudaMemsetAsync(buffers[2], 0xa5, yb + 64, stream) == cudaSuccess);
    assert(lie_spark_q8_qsa_prefill_enqueue(&a, codes, scales, NULL) == LIE_OK);
    unsigned char guards[64];
    assert(cudaMemcpyAsync(actual, a.output.data, yb, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
    assert(cudaMemcpyAsync(guards, buffers[2], 32, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
    assert(cudaMemcpyAsync(guards + 32, (unsigned char *)a.output.data + yb, 32, cudaMemcpyDeviceToHost, stream) == cudaSuccess);
    assert(cudaStreamSynchronize(stream) == cudaSuccess);
    for (size_t i = 0; i < elements; ++i) {
        if (expected[i] != actual[i]) {
            fprintf(stderr, "QSA row %zu column %zu expected %#06x actual %#06x\n",
                i / n, i % n, expected[i], actual[i]);
            return 1;
        }
    }
    for (unsigned i = 0; i < sizeof(guards); ++i) assert(guards[i] == 0xa5);
    assert(cudaStreamDestroy(stream) == cudaSuccess);
    for (unsigned i = 0; i < sizeof(buffers) / sizeof(*buffers); ++i)
        assert(cudaFree(buffers[i]) == cudaSuccess);
    free(actual);
    free(expected);
    free(input);
    free(weights);
    printf("original Q8 QSA N%u/K%u: all %zu BF16 entries exact, output guards intact\n", n, k, elements);
    return 0;
}
