/* SPDX-License-Identifier: MIT */
/* CUDA numeric check for Qwen's original-encoding dense Q8_0 matmul tiles. */
#include "lie/cuda_q8_0_mm.h"
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { OUTPUTS = 7, K = 64, Q8_BLOCK_BYTES = 34 };
typedef struct { void *data; size_t bytes; } allocation;

static int cuda_ok(cudaError_t status, const char *where) {
    if (status == cudaSuccess) return 1;
    fprintf(stderr, "%s: %s\n", where, cudaGetErrorString(status));
    return 0;
}

static int device_alloc(allocation *a, size_t bytes, const void *host) {
    a->bytes = bytes;
    if (!bytes) return host == NULL;
    if (!cuda_ok(cudaMalloc(&a->data, bytes), "cudaMalloc")) return 0;
    return !host || cuda_ok(cudaMemcpy(a->data, host, bytes,
                                       cudaMemcpyHostToDevice), "H2D");
}

static void device_free(allocation *a) {
    if (a->data) cudaFree(a->data);
    *a = (allocation){0};
}

static uint16_t bf16_from_int(int32_t value) {
    const float f = (float)value;
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    return (uint16_t)(bits >> 16u);
}

static uint16_t bf16_from_float(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += UINT32_C(0x7fff) + ((bits >> 16u) & 1u);
    return (uint16_t)(bits >> 16u);
}

static int input_value(uint32_t row, uint32_t col) {
    return (int)((row * 3u + col * 7u) % 9u) - 4;
}

static int weight_value(uint32_t output, uint32_t col) {
    return (int)((output * 11u + col * 3u) % 15u) - 7;
}

static int run_case(uint32_t rows, uint32_t output_f32, cudaStream_t stream) {
    allocation x = {0}, weights = {0}, output = {0};
    uint16_t *host_x = NULL;
    uint8_t *host_weights = NULL;
    void *host_output = NULL;
    int ok = 0;
    const uint32_t blocks = K / 32u;
    const size_t x_bytes = (size_t)rows * K * sizeof(uint16_t);
    const size_t weight_row_bytes = (size_t)blocks * Q8_BLOCK_BYTES;
    const size_t weight_bytes = (size_t)OUTPUTS * weight_row_bytes;
    const size_t output_element_bytes = output_f32 ? sizeof(float) : sizeof(uint16_t);
    const size_t output_bytes = (size_t)rows * OUTPUTS * output_element_bytes;
    host_x = malloc(x_bytes);
    host_weights = malloc(weight_bytes);
    host_output = malloc(output_bytes);
    if (!host_x || !host_weights || !host_output) goto done;

    for (uint32_t row = 0; row < rows; ++row)
        for (uint32_t col = 0; col < K; ++col)
            host_x[(size_t)row * K + col] =
                bf16_from_int(input_value(row, col));

    for (uint32_t output_row = 0; output_row < OUTPUTS; ++output_row)
        for (uint32_t block = 0; block < blocks; ++block) {
            uint8_t *encoded = host_weights +
                (size_t)output_row * weight_row_bytes +
                (size_t)block * Q8_BLOCK_BYTES;
            encoded[0] = 0x00u;
            encoded[1] = 0x3cu; /* FP16 scale 1.0 */
            int8_t *q = (int8_t *)(encoded + 2u);
            for (uint32_t lane = 0; lane < 32u; ++lane)
                q[lane] = (int8_t)weight_value(output_row, block * 32u + lane);
        }

    if (!device_alloc(&x, x_bytes, host_x) ||
        !device_alloc(&weights, weight_bytes, host_weights) ||
        !device_alloc(&output, output_bytes, NULL)) goto done;

    lie_cuda_q8_0_mm_args args = {
        .abi_version = LIE_CUDA_Q8_0_MM_ABI,
        .struct_bytes = sizeof(args),
        .m = rows,
        .n = OUTPUTS,
        .k = K,
        .input_stride = K,
        .output_f32 = output_f32,
        .stream = stream,
        .x = {x.data, x.bytes},
        .weights = {weights.data, weights.bytes},
        .output = {output.data, output.bytes}
    };
    lie_cuda_q8_0_mm_sizes sizes = {0};
    lie_error error = {0};
    lie_status status = lie_cuda_q8_0_mm_validate(&args, &sizes, &error);
    if (status != LIE_OK) {
        fprintf(stderr, "Q8_0 validate (M=%u): %s\n", rows, error.message);
        goto done;
    }
    const uint32_t expected_rows_per_cta = rows >= 16u ? 16u : 4u;
    if (sizes.rows_per_cta != expected_rows_per_cta) {
        fprintf(stderr, "Q8_0 tile mismatch (M=%u): got %u expected %u\n",
                rows, sizes.rows_per_cta, expected_rows_per_cta);
        goto done;
    }
    status = lie_cuda_q8_0_mm_enqueue(&args, &error);
    if (status != LIE_OK) {
        fprintf(stderr, "Q8_0 enqueue (M=%u): %s\n", rows, error.message);
        goto done;
    }
    if (!cuda_ok(cudaStreamSynchronize(stream), "synchronize Q8_0")) goto done;
    if (!cuda_ok(cudaMemcpy(host_output, output.data, output_bytes,
                            cudaMemcpyDeviceToHost), "D2H Q8_0")) goto done;

    for (uint32_t row = 0; row < rows; ++row)
        for (uint32_t output_row = 0; output_row < OUTPUTS; ++output_row) {
            int32_t expected = 0;
            for (uint32_t col = 0; col < K; ++col)
                expected += input_value(row, col) * weight_value(output_row, col);
            const size_t at = (size_t)row * OUTPUTS + output_row;
            if (output_f32) {
                const float actual = ((const float *)host_output)[at];
                if (actual != (float)expected) {
                    fprintf(stderr,
                            "Q8_0 F32 mismatch M=%u row=%u col=%u: %.9g != %d\n",
                            rows, row, output_row, actual, expected);
                    goto done;
                }
            } else if (((const uint16_t *)host_output)[at] !=
                       bf16_from_float((float)expected)) {
                fprintf(stderr,
                        "Q8_0 BF16 mismatch M=%u row=%u col=%u\n",
                        rows, row, output_row);
                goto done;
            }
        }
    ok = 1;
done:
    device_free(&x);
    device_free(&weights);
    device_free(&output);
    free(host_x);
    free(host_weights);
    free(host_output);
    return ok;
}

int main(void) {
    int devices = 0;
    cudaError_t status = cudaGetDeviceCount(&devices);
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA device query: %s\n", cudaGetErrorString(status));
        return 77;
    }
    if (!devices) return 77;

    cudaStream_t stream = NULL;
    if (!cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                 "create stream")) return 1;
    const uint32_t rows[] = {1u, 4u, 15u, 16u, 17u, 33u};
    int ok = 1;
    for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]) && ok; ++i) {
        const uint32_t output_f32 = (uint32_t)(i & 1u);
        ok = run_case(rows[i], output_f32, stream);
    }
    const int sync_ok = cuda_ok(cudaStreamSynchronize(stream), "final synchronize");
    const int destroy_ok = cuda_ok(cudaStreamDestroy(stream), "destroy stream");
    return ok && sync_ok && destroy_ok ? 0 : 1;
}
