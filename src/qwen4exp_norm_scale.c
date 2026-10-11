/* SPDX-License-Identifier: MIT */
#include "lie/qwen4exp_norm_scale.h"
#include "lie/weight_decode.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static lie_status fail(lie_error *e, lie_status s, const char *message) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", message);
    return s;
}

lie_status lie_qwen4exp_norm_decode(uint32_t type, const void *encoded,
    size_t bytes, size_t elements, float *decoded, size_t capacity,
    lie_error *e) {
    lie_weight_encoding encoding;
    switch (type) {
        case LIE_GGUF_F32: encoding = LIE_WEIGHT_ENCODING_F32; break;
        case LIE_GGUF_F16: encoding = LIE_WEIGHT_ENCODING_F16; break;
        case LIE_GGUF_BF16: encoding = LIE_WEIGHT_ENCODING_BF16; break;
        case LIE_GGUF_Q8_0: encoding = LIE_WEIGHT_ENCODING_Q8_0; break;
        default:
            return fail(e, LIE_UNSUPPORTED,
                "Qwen4Exp cscale source must be F32, F16, BF16 or Q8_0");
    }
    lie_weight_status s = lie_weight_decode_f32(encoding, encoded, bytes,
        elements, decoded, capacity);
    if (s == LIE_WEIGHT_OK) return LIE_OK;
    if (s == LIE_WEIGHT_BUFFER_SMALL)
        return fail(e, LIE_BUFFER_SMALL, "Qwen4Exp cscale output buffer is too small");
    return fail(e, LIE_INVALID, "Qwen4Exp cscale source has invalid encoding geometry or spans");
}

lie_status lie_qwen4exp_norm_mean(const float *values, size_t n, float *mean,
    lie_error *e) {
    if (!values || !mean || !n)
        return fail(e, LIE_INVALID, "Qwen4Exp cscale mean arguments are invalid");
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(values[i]))
            return fail(e, LIE_INVALID, "Qwen4Exp cscale vector contains a non-finite value");
        sum += values[i];
        if (!isfinite(sum))
            return fail(e, LIE_INVALID, "Qwen4Exp cscale vector mean overflows F32");
    }
    float result = sum / (float)n;
    if (!isfinite(result))
        return fail(e, LIE_INVALID, "Qwen4Exp cscale vector mean is non-finite");
    *mean = result;
    return LIE_OK;
}

static void sort(float *values, size_t n) {
    for (size_t i = 1; i < n; ++i) {
        float value = values[i];
        size_t j = i;
        while (j && values[j - 1] > value) {
            values[j] = values[j - 1];
            --j;
        }
        values[j] = value;
    }
}

lie_status lie_qwen4exp_norm_classify(const float means[
    LIE_QWEN4EXP_NORM_SAMPLE_LAYERS], lie_qwen4exp_norm_mode *mode,
    lie_error *e) {
    if (!means || !mode)
        return fail(e, LIE_INVALID, "Qwen4Exp cscale classification arguments are absent");
    float ordered[LIE_QWEN4EXP_NORM_SAMPLE_LAYERS];
    size_t above_half = 0;
    for (size_t i = 0; i < LIE_QWEN4EXP_NORM_SAMPLE_LAYERS; ++i) {
        if (!isfinite(means[i]))
            return fail(e, LIE_INVALID, "Qwen4Exp cscale sample contains a non-finite mean");
        ordered[i] = means[i];
        above_half += means[i] > 0.5f;
    }
    sort(ordered, LIE_QWEN4EXP_NORM_SAMPLE_LAYERS);
    float median = (ordered[23] + ordered[24]) * 0.5f;
    double positive_fraction = (double)above_half /
        (double)LIE_QWEN4EXP_NORM_SAMPLE_LAYERS;
    int around_one = positive_fraction >= 0.9 && median >= 0.75f && median <= 1.5f;
    int centered = positive_fraction <= 0.1 && median >= -0.5f && median <= 0.25f;
    if (!around_one && !centered)
        return fail(e, LIE_INVALID,
            "Qwen4Exp cscale storage is neither around-one nor centered around-zero");
    *mode = around_one ? LIE_QWEN4EXP_NORM_AROUND_ONE : LIE_QWEN4EXP_NORM_CENTERED;
    return LIE_OK;
}

lie_status lie_qwen4exp_norm_prepare(const float *source, size_t n,
    lie_qwen4exp_norm_mode mode, float *gamma, size_t capacity, lie_error *e) {
    if (!source || !gamma || !n || n > SIZE_MAX / sizeof(*gamma) ||
        (mode != LIE_QWEN4EXP_NORM_AROUND_ONE && mode != LIE_QWEN4EXP_NORM_CENTERED))
        return fail(e, LIE_INVALID, "Qwen4Exp cscale preparation arguments are invalid");
    if (capacity < n)
        return fail(e, LIE_BUFFER_SMALL, "Qwen4Exp cscale output buffer is too small");
    size_t bytes = n * sizeof(*gamma);
    uintptr_t src = (uintptr_t)source, dst = (uintptr_t)gamma;
    if (bytes > UINTPTR_MAX - src || bytes > UINTPTR_MAX - dst ||
        (src != dst && src < dst + bytes && dst < src + bytes))
        return fail(e, LIE_INVALID, "Qwen4Exp cscale source and destination overlap partially");
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(source[i]) ||
            (mode == LIE_QWEN4EXP_NORM_CENTERED && !isfinite(1.0f + source[i])))
            return fail(e, LIE_INVALID, "Qwen4Exp cscale vector contains a non-finite value");
    }
    if (mode == LIE_QWEN4EXP_NORM_AROUND_ONE) {
        if (source != gamma) memmove(gamma, source, bytes);
    } else {
        for (size_t i = 0; i < n; ++i) gamma[i] = 1.0f + source[i];
    }
    return LIE_OK;
}
