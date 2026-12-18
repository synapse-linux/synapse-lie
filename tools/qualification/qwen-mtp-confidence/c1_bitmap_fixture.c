/* SPDX-License-Identifier: MIT */
/* Test-only entry linked with the exact production attention objects.
 * Compare all output words on three distinct sparse masks, without timing. */
#include "lie/hip_qwen_attention.h"
#include <hip/hip_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    chunk = 2048, width = 24 * 256, stride = 2 * 256, words = chunk * width,
    guard = 128, capacity = 262273, mask_stride = (capacity + 127) / 128
};

static void checked(hipError_t code) {
    if (code != hipSuccess) {
        fprintf(stderr, "%s\n", hipGetErrorString(code));
        exit(1);
    }
}

static void *device(const void *src, size_t bytes) {
    void *p = NULL;
    checked(hipMalloc(&p, bytes));
    if (src) checked(hipMemcpy(p, src, bytes, hipMemcpyHostToDevice));
    return p;
}

static uint32_t next(uint32_t *state) {
    *state = 1664525u * *state + 1013904223u;
    return *state;
}

static int mismatch(uint32_t a, uint32_t b) {
    return a != b || (a & 0x7f800000u) == 0x7f800000u;
}

static int run(void) {
    if (getenv("LIE_DIAG_F32_BITMAP_DPP") || !mismatch(1, 0) ||
        !mismatch(0x7fc00000, 0x7fc00000) || mismatch(0, 0)) return 2;
    const size_t qbytes = words * sizeof(float), outbytes = qbytes + 2 * guard * sizeof(float);
    const size_t kvbytes = 4 * chunk * stride * sizeof(uint16_t);
    const size_t maskbytes = chunk * mask_stride * sizeof(uint32_t);
    float *q = malloc(qbytes);
    uint16_t *k = malloc(kvbytes), *v = malloc(kvbytes);
    uint32_t *mask = malloc(maskbytes), *a = malloc(outbytes), *b = malloc(outbytes);
    if (!q || !k || !v || !mask || !a || !b) return 3;
    uint32_t seed = 137;
    for (size_t i = 0; i < words; ++i)
        q[i] = ((int)(next(&seed) >> 16) - 32768) * 0x1p-14f;
    /* Finite signed binary16 inputs with independent exponent ranges. */
    for (size_t i = 0; i < kvbytes / sizeof(*k); ++i) {
        k[i] = 0x3000u | ((next(&seed) >> 16) & 0x8fffu);
        v[i] = 0x3800u | ((next(&seed) >> 16) & 0x87ffu);
    }
    const float *dq = device(q, qbytes);
    void *dk = device(k, kvbytes), *dv = device(v, kvbytes);
    float *da = device(NULL, outbytes), *db = device(NULL, outbytes);
    const lie_qwen_attention_plan plan = {
        .heads_per_block = 3, .sparse = true, .launch = {8, chunk, 1, 256}
    };
    for (uint32_t pos = chunk; pos <= 3 * chunk; pos += chunk) {
        memset(mask, 0, maskbytes);
        for (size_t row = 0; row < chunk; ++row) {
            unsigned n = (pos + row + 1) / 4;
            /* Odd stride coprime to 512 scatters exactly 512 selected blocks
             * across the available prefix, varying by row and frontier. */
            for (unsigned j = 0; j < 512; ++j) {
                unsigned bin = (j * 157u + row) % 512;
                unsigned begin = bin * n / 512, end = (bin + 1) * n / 512;
                unsigned id = begin + (next(&seed) >> 16) % (end - begin);
                mask[row * mask_stride + id / 32] |= 1u << (id % 32);
            }
        }
        void *dm = device(mask, maskbytes), *dp = device(&pos, sizeof(pos));
        checked(hipMemset(da, 0xff, outbytes));
        checked(hipMemset(db, 0xff, outbytes));
        if (!lie_hip_qwen_attention_head_triple(&plan, dq, dk, dv, dm, mask_stride,
                                                da + guard, dp, NULL) ||
            !lie_hip_qwen_attention_head_triple_bitmap_dpp(&plan, dq, dk, dv, dm,
                                                           mask_stride, db + guard, dp, NULL))
            return 4;
        checked(hipMemcpy(a, da, outbytes, hipMemcpyDeviceToHost));
        checked(hipMemcpy(b, db, outbytes, hipMemcpyDeviceToHost));
        size_t errors = 0;
        for (size_t i = 0; i < words; ++i) errors += mismatch(a[i + guard], b[i + guard]);
        for (size_t i = 0; i < guard; ++i)
            if (a[i] != UINT32_MAX || b[i] != UINT32_MAX ||
                a[words + guard + i] != UINT32_MAX || b[words + guard + i] != UINT32_MAX)
                return 5;
        if (!mismatch(a[guard], b[guard] ^ 1u)) return 6;
        printf("{\"start\":%u,\"words\":%u,\"mask_stride\":%u,\"differences\":%zu}\n",
               pos, words, mask_stride, errors);
        if (errors) return 7;
        checked(hipFree(dm));
        checked(hipFree(dp));
    }
    checked(hipFree(da));
    checked(hipFree(db));
    checked(hipFree((void *)dq));
    checked(hipFree(dk));
    checked(hipFree(dv));
    free(q);
    free(k);
    free(v);
    free(mask);
    free(a);
    free(b);
    return 0;
}

int __wrap_main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--build-info")) {
        puts("{\"synthetic\":true,\"test\":\"sparse-bitmap-dpp-262273\"}");
        return 0;
    }
    return argc == 1 ? run() : 8;
}
