/* SPDX-License-Identifier: MIT */
/* Synthetic device oracle. Compare every row against the existing singleton
 * launch, including a non-packed input stride and guards around the output. */
#include "lie/cuda_qwen4exp_scalar_mm.h"
#include "lie/gguf.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { K = 2560, ROWS = 8 };
#define CHECK(call) do { cudaError_t rc_ = (call); if (rc_ != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(rc_)); return 1; } } while (0)

static uint32_t random_bits(uint32_t *state) {
    *state = 1664525u * *state + 1013904223u;
    return *state;
}

int main(void) {
    int devices = 0;
    cudaError_t rc = cudaGetDeviceCount(&devices);
    if (rc == cudaErrorNoDevice || (rc == cudaSuccess && !devices)) return 77;
    CHECK(rc);
    uint16_t x[ROWS * (K + 3)];
    float weight[K];
    uint32_t seed = 41u;
    for (size_t i = 0; i < sizeof(x) / sizeof(*x); ++i) {
        uint32_t bits = random_bits(&seed);
        x[i] = (uint16_t)(((bits >> 16) & 0x8000u) | (0x3c00u + (bits & 0x3ffu)));
    }
    for (unsigned i = 0; i < K; ++i) {
        uint32_t bits = random_bits(&seed);
        weight[i] = ((int)(bits >> 8) - 8388608) * 0x1p-25f;
    }
    uint32_t got[ROWS + 2], ref[ROWS];
    void *dx, *dw, *dy, *dr;
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    CHECK(cudaMalloc(&dx, sizeof(x)));
    CHECK(cudaMalloc(&dw, sizeof(weight)));
    CHECK(cudaMalloc(&dy, sizeof(got)));
    CHECK(cudaMalloc(&dr, sizeof(ref)));
    CHECK(cudaMemcpy(dx, x, sizeof(x), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dw, weight, sizeof(weight), cudaMemcpyHostToDevice));
    lie_error error = {0};
    lie_cuda_qwen4exp_scalar_mm_args a = {
        .abi_version = LIE_CUDA_QWEN4EXP_SCALAR_MM_ABI, .struct_bytes = sizeof(a),
        .m = ROWS, .n = 1u, .k = K, .input_stride = K,
        .weight_type = LIE_GGUF_F32, .output_f32 = 1u, .stream = stream,
        .x = {dx, sizeof(x)}, .weights = {dw, sizeof(weight)}, .output = {(float *)dy + 1, sizeof(ref)}
    };
    for (unsigned stride = K; stride <= K + 3; stride += 3) {
        a.input_stride = stride;
        for (unsigned i = 0; i < ROWS; ++i) {
            lie_cuda_qwen4exp_scalar_mm_args single = a;
            single.m = 1;
            single.x = (lie_cuda_span){(uint16_t *)dx + i * stride, K * sizeof(uint16_t)};
            single.output = (lie_cuda_span){(float *)dr + i, sizeof(float)};
            assert(lie_cuda_qwen4exp_scalar_mm_enqueue(&single, &error) == LIE_OK);
        }
        CHECK(cudaStreamSynchronize(stream));
        CHECK(cudaMemcpy(ref, dr, sizeof(ref), cudaMemcpyDeviceToHost));
        assert(ref[0] != ref[1]);
        for (unsigned rows = 2; rows <= ROWS; ++rows) {
            a.m = rows;
            a.output.bytes = rows * sizeof(float);
            CHECK(cudaMemsetAsync(dy, 0xa5, sizeof(got), stream));
            assert(lie_cuda_qwen4exp_scalar_mm_shared_gate_decode_enqueue(&a, &error) == LIE_OK);
            CHECK(cudaStreamSynchronize(stream));
            CHECK(cudaMemcpy(got, dy, sizeof(got), cudaMemcpyDeviceToHost));
            assert(memcmp(got + 1, ref, a.output.bytes) == 0);
            assert(got[0] == 0xa5a5a5a5u);
            for (unsigned i = rows + 1; i < ROWS + 2; ++i) assert(got[i] == 0xa5a5a5a5u);
        }
    }
#define REJECT(field, value) do { lie_cuda_qwen4exp_scalar_mm_args bad = a; bad.field = (value); \
    assert(lie_cuda_qwen4exp_scalar_mm_shared_gate_decode_enqueue(&bad, &error) == LIE_INVALID); } while (0)
    REJECT(m, 1u);
    REJECT(m, 9u);
    REJECT(k, K - 1);
    REJECT(n, 2u);
    REJECT(weight_type, LIE_GGUF_F16);
    REJECT(output_f32, 0u);
    REJECT(output.bytes, sizeof(float));
    CHECK(cudaFree(dr));
    CHECK(cudaFree(dy));
    CHECK(cudaFree(dw));
    CHECK(cudaFree(dx));
    CHECK(cudaStreamDestroy(stream));
    puts("PASS shared gate, 70 FP32 rows, widths 2..8, two strides, guards and seven rejections");
    return 0;
}
