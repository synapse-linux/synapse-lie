/* SPDX-License-Identifier: MIT */
#include "lie/qwen4exp_norm_scale.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static void put16(unsigned char *p, unsigned v) {
    p[0] = (unsigned char)v; p[1] = (unsigned char)(v >> 8);
}

static void put32(unsigned char *p, unsigned v) {
    p[0] = (unsigned char)v; p[1] = (unsigned char)(v >> 8);
    p[2] = (unsigned char)(v >> 16); p[3] = (unsigned char)(v >> 24);
}

int main(void) {
    lie_error error = {{0}};
    float decoded[32];
    unsigned char f32[8], f16[4], bf16[4], q8[34];
    put32(f32, 0x3fa00000u); put32(f32 + 4, 0xbf000000u);
    assert(lie_qwen4exp_norm_decode(LIE_GGUF_F32, f32, sizeof(f32), 2,
        decoded, 32, &error) == LIE_OK);
    assert(decoded[0] == 1.25f && decoded[1] == -0.5f);
    put16(f16, 0x3c00u); put16(f16 + 2, 0xc000u);
    assert(lie_qwen4exp_norm_decode(LIE_GGUF_F16, f16, sizeof(f16), 2,
        decoded, 32, &error) == LIE_OK);
    assert(decoded[0] == 1.0f && decoded[1] == -2.0f);
    put16(bf16, 0x3f80u); put16(bf16 + 2, 0xbf00u);
    assert(lie_qwen4exp_norm_decode(LIE_GGUF_BF16, bf16, sizeof(bf16), 2,
        decoded, 32, &error) == LIE_OK);
    assert(decoded[0] == 1.0f && decoded[1] == -0.5f);
    put16(q8, 0x3c00u);
    for (unsigned i = 0; i < 32; ++i) q8[2 + i] = (unsigned char)(i ? 1u : 3u);
    assert(lie_qwen4exp_norm_decode(LIE_GGUF_Q8_0, q8, sizeof(q8), 32,
        decoded, 32, &error) == LIE_OK);
    assert(decoded[0] == 3.0f && decoded[1] == 1.0f);
    assert(lie_qwen4exp_norm_decode(LIE_GGUF_Q2_K, q8, sizeof(q8), 32,
        decoded, 32, &error) == LIE_UNSUPPORTED);
    float mean = -9.0f;
    assert(lie_qwen4exp_norm_mean(decoded, 2, &mean, &error) == LIE_OK);
    assert(mean == 2.0f);
    float bad_mean[] = {1.0f, INFINITY};
    assert(lie_qwen4exp_norm_mean(bad_mean, 2, &mean, &error) == LIE_INVALID);
    assert(mean == 2.0f);

    float means[LIE_QWEN4EXP_NORM_SAMPLE_LAYERS];
    lie_qwen4exp_norm_mode mode = 0;
    for (size_t i = 0; i < LIE_QWEN4EXP_NORM_SAMPLE_LAYERS; ++i) means[i] = 1.0f;
    assert(lie_qwen4exp_norm_classify(means, &mode, &error) == LIE_OK);
    assert(mode == LIE_QWEN4EXP_NORM_AROUND_ONE);
    for (size_t i = 0; i < LIE_QWEN4EXP_NORM_SAMPLE_LAYERS; ++i) means[i] = 0.0f;
    for (size_t i = 0; i < 4; ++i) means[i] = 0.75f;
    assert(lie_qwen4exp_norm_classify(means, &mode, &error) == LIE_OK);
    assert(mode == LIE_QWEN4EXP_NORM_CENTERED);
    for (size_t i = 0; i < LIE_QWEN4EXP_NORM_SAMPLE_LAYERS; ++i) means[i] = 0.5f;
    assert(lie_qwen4exp_norm_classify(means, &mode, &error) == LIE_INVALID);
    means[0] = NAN;
    assert(lie_qwen4exp_norm_classify(means, &mode, &error) == LIE_INVALID);

    float source[] = {-1.0f, -0.25f, 0.0f, 0.5f};
    float gamma[] = {77.0f, 77.0f, 77.0f, 77.0f};
    assert(lie_qwen4exp_norm_prepare(source, 4, LIE_QWEN4EXP_NORM_CENTERED,
        gamma, 4, &error) == LIE_OK);
    assert(gamma[0] == 0.0f && gamma[1] == 0.75f && gamma[2] == 1.0f && gamma[3] == 1.5f);
    assert(source[0] == -1.0f);
    float in_place[] = {0.25f, 1.0f};
    assert(lie_qwen4exp_norm_prepare(in_place, 2, LIE_QWEN4EXP_NORM_CENTERED,
        in_place, 2, &error) == LIE_OK);
    assert(in_place[0] == 1.25f && in_place[1] == 2.0f);
    float invalid[] = {0.5f, NAN};
    gamma[0] = 91.0f; gamma[1] = 92.0f;
    assert(lie_qwen4exp_norm_prepare(invalid, 2, LIE_QWEN4EXP_NORM_CENTERED,
        gamma, 2, &error) == LIE_INVALID);
    assert(gamma[0] == 91.0f && gamma[1] == 92.0f);
    assert(lie_qwen4exp_norm_prepare(source, 4, LIE_QWEN4EXP_NORM_AROUND_ONE,
        gamma, 3, &error) == LIE_BUFFER_SMALL);

    puts("Qwen4Exp TensorFold cscale decoding/classification/preparation PASS (NOT-INFERENCE)");
    return 0;
}
