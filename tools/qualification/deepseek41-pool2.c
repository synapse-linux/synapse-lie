/* SPDX-License-Identifier: MIT */
#include "deepseek41_pool2_reference.h"
#include "lie/deepseek41_pool2.h"

#include <hip/hip_runtime_api.h>
#include <stdio.h>
#include <string.h>

enum { width = 512, rows = 8, output_rows = rows / 2 + 1 };

typedef struct {
    float kv[rows][width], scores[rows][width];
    float previous_kv[width], previous_scores[width];
    float output[output_rows][width];
} operands;

static bool checked(hipError_t status) {
    if (status == hipSuccess)
        return true;
    fprintf(stderr, "HIP: %s\n", hipGetErrorString(status));
    return false;
}

static bool launch(operands *d, hipStream_t stream, uint32_t first, uint32_t count) {
    const lie_deepseek41_pool2_request request = {width, first, count};
    const size_t row_bytes = sizeof(d->kv[0]);
    const uint32_t pairs = (count + (first & 1u)) / 2u;
    const lie_deepseek41_pool2_buffers spans = {
        .kv = {d->kv + first, count * row_bytes},
        .scores = {d->scores + first, count * row_bytes},
        .previous_kv = {d->previous_kv, row_bytes},
        .previous_scores = {d->previous_scores, row_bytes},
        .output = {d->output + first / 2u, pairs * row_bytes},
    };
    return lie_hip_deepseek41_pool2(&request, &spans, stream);
}

static bool trial(operands *device, hipStream_t stream, const operands *initial,
                  const operands *expected, const uint32_t *chunks, size_t count) {
    if (!checked(hipMemcpy(device, initial, sizeof(*device), hipMemcpyHostToDevice)))
        return false;
    uint32_t first = 0;
    for (size_t i = 0; i < count; ++i) {
        if (!launch(device, stream, first, chunks[i])) {
            fprintf(stderr, "Pool launch refused at physical row %u\n", first);
            return false;
        }
        first += chunks[i];
    }
    operands actual;
    if (!checked(hipStreamSynchronize(stream)) ||
        !checked(hipMemcpy(&actual, device, sizeof(actual), hipMemcpyDeviceToHost)))
        return false;
    if (memcmp(&actual, expected, sizeof(actual)) != 0) {
        fprintf(stderr, "Pool operands, output, guard or carry differ from the CPU oracle\n");
        return false;
    }
    printf("chunks=%zu pooled_f32=%u carry_f32=%u guard_f32=%u bitwise=PASS\n",
           count, (rows / 2u) * width, 2u * width, (unsigned)width);
    return true;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--build-info") == 0) {
        puts("DeepSeek V4.1 production pool2 synthetic fixture v1");
        return 0;
    }
    if (argc != 2 || strcmp(argv[1], "--run") != 0)
        return 2;
    hipDeviceProp_t props;
    if (!checked(hipGetDeviceProperties(&props, 0)) ||
        strncmp(props.gcnArchName, "gfx1151", 7) != 0)
        return 1;
    operands initial = {0};
    for (unsigned r = 0; r < rows; ++r) {
        for (unsigned x = 0; x < width; ++x) {
            initial.kv[r][x] = (float)((int)((17 * r + 13 * x) % 129) - 64) / 32.0f;
            initial.scores[r][x] = (float)((int)((3 * x + r) % 11) - 5) / 2.0f;
        }
    }
    for (unsigned x = 0; x < width; ++x) {
        initial.kv[0][x] = 1.0f;
        initial.kv[1][x] = 1.0078125f;
        initial.scores[1][x] = initial.scores[0][x];
        initial.output[rows / 2][x] = -999.0f;
    }
    operands expected = initial;
    uint32_t pairs = 0;
    if (lie_deepseek41_pool2_reference(&initial.kv[0][0], width * rows,
        &initial.scores[0][0], width * rows, initial.previous_kv, initial.previous_scores,
        width, width, rows, 0, &expected.output[0][0], width * (rows / 2),
        expected.previous_kv, expected.previous_scores, width, &pairs, NULL) != LIE_OK ||
        pairs != rows / 2 || expected.output[0][0] != 1.0f)
        return 1;
    hipStream_t stream;
    if (!checked(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking)))
        return 1;
    operands *device = NULL;
    const uint32_t whole[] = {rows}, split[] = {1, 2, 1, 3, 1};
    bool ok = checked(hipMalloc((void **)&device, sizeof(*device)));
    if (ok)
        ok = trial(device, stream, &initial, &expected, whole, 1) &&
             trial(device, stream, &initial, &expected, split, sizeof(split) / sizeof(split[0]));
    if (device) {
        ok &= checked(hipStreamSynchronize(stream));
        ok &= checked(hipFree(device));
    }
    ok &= checked(hipStreamDestroy(stream));
    return ok ? 0 : 1;
}
