/* SPDX-License-Identifier: MIT */
#include "lie/weight_decode.h"
#include <assert.h>
#include <fenv.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static void half_bytes(unsigned char *p, uint16_t h) {
    p[0] = (unsigned char)h; p[1] = (unsigned char)(h >> 8);
}
/* Independent arithmetic reference; no bit-level half expansion or BF16
 * integer-rounding implementation is shared with the converter. */
static double half_value(uint16_t h) {
    unsigned exponent = (h >> 10) & 31, mantissa = h & 1023;
    double v = exponent ? ldexp(1.0 + mantissa / 1024.0, (int)exponent - 15)
                        : ldexp((double)mantissa, -24);
    return h & 0x8000 ? -v : v;
}
static uint16_t expected_bf16(double value) {
    if (value == 0) return signbit(value) ? 0x8000 : 0;
    int exponent;
    double fraction = frexp(fabs(value), &exponent);
    float rounded = (float)ldexp(nearbyint(fraction * 256), exponent - 8);
    if (signbit(value)) rounded = -rounded;
    uint32_t bits; memcpy(&bits, &rounded, sizeof(bits));
    assert(!(bits & 0xffffu));
    return (uint16_t)(bits >> 16);
}
int main(void) {
    assert(fesetround(FE_TONEAREST) == 0);
    unsigned char data[272]; uint16_t out[258];
    size_t checked = 0;
    for (unsigned h = 0; h <= UINT16_MAX; ++h) {
        half_bytes(data, (uint16_t)h); out[0] = 0xdead;
        lie_weight_status status = lie_weight_decode_bf16(
            LIE_WEIGHT_F16, data, 2, 1, out, 1);
        if ((h & 0x7c00) == 0x7c00) {
            assert(status == LIE_WEIGHT_NONFINITE && out[0] == 0xdead);
        } else {
            assert(status == LIE_WEIGHT_OK);
            assert(out[0] == expected_bf16(half_value((uint16_t)h)));
            ++checked;
        }
    }
    size_t quantized = 0;
    for (unsigned h = 0; h <= UINT16_MAX; h += 31) {
        if ((h & 0x7c00) == 0x7c00) continue;
        for (unsigned b = 0; b < 8; ++b) {
            half_bytes(data + b * 34, (uint16_t)h);
            for (unsigned j = 0; j < 32; ++j)
                data[b * 34 + 2 + j] = (unsigned char)(b * 32 + j);
        }
        out[0] = out[257] = 0xbeef;
        assert(lie_weight_decode_bf16(LIE_WEIGHT_Q8_0, data, sizeof(data),
            256, out + 1, 256) == LIE_WEIGHT_OK);
        assert(out[0] == 0xbeef && out[257] == 0xbeef);
        for (unsigned q = 0; q < 256; ++q) {
            int signed_q = q >= 128 ? (int)q - 256 : (int)q;
            assert(out[q + 1] == expected_bf16(half_value((uint16_t)h) * signed_q));
            ++quantized;
        }
    }
    memset(out, 0x55, sizeof(out));
    half_bytes(data + 7 * 34, 0x7c01);
    assert(lie_weight_decode_bf16(LIE_WEIGHT_Q8_0, data, sizeof(data),
        256, out + 1, 256) == LIE_WEIGHT_NONFINITE);
    for (unsigned i = 0; i < 258; ++i) assert(out[i] == 0x5555);
    assert(lie_weight_decode_bf16(LIE_WEIGHT_Q8_0, data, 271, 256, out, 258) == LIE_WEIGHT_INVALID);
    assert(lie_weight_decode_bf16(LIE_WEIGHT_Q8_0, data, 272, 255, out, 258) == LIE_WEIGHT_INVALID);
    assert(lie_weight_decode_bf16(LIE_WEIGHT_Q8_0, data, 272, 256, out, 255) == LIE_WEIGHT_BUFFER_SMALL);
    assert(lie_weight_decode_bf16(LIE_WEIGHT_F16, data, 2, 1, (uint16_t *)data, 1) == LIE_WEIGHT_INVALID);
    assert(lie_weight_decode_bf16(LIE_WEIGHT_F16, data, 2, SIZE_MAX, out, 258) == LIE_WEIGHT_INVALID);
    assert(lie_weight_decode_bf16((lie_weight_encoding)99, data, 2, 1, out, 1) == LIE_WEIGHT_INVALID);
    assert(lie_weight_decode_bf16(LIE_WEIGHT_F16, NULL, 2, 1, out, 1) == LIE_WEIGHT_INVALID);
    assert(lie_weight_decode_bf16(LIE_WEIGHT_F16, data, 2, 1, NULL, 1) == LIE_WEIGHT_INVALID);
    assert(lie_weight_decode_bf16(LIE_WEIGHT_F16, data, 0, 0, out, 258) == LIE_WEIGHT_INVALID);
    size_t row_bytes = 0;
    assert(lie_weight_row_bytes(LIE_WEIGHT_BF16, 4, &row_bytes) == LIE_WEIGHT_OK && row_bytes == 8);
    assert(lie_weight_row_bytes(LIE_WEIGHT_IQ4_NL, 32, &row_bytes) == LIE_WEIGHT_OK && row_bytes == 18);
    assert(lie_weight_row_bytes(LIE_WEIGHT_IQ4_NL, 31, &row_bytes) == LIE_WEIGHT_INVALID);
    const unsigned char bf16_row[8] = {0x80, 0x3f, 0x00, 0x80, 0xc0, 0x7f, 0x80, 0x7f};
    float f32[32] = {0};
    assert(lie_weight_decode_f32(LIE_WEIGHT_BF16, bf16_row, 8, 4, f32, 32) == LIE_WEIGHT_OK);
    assert(f32[0] == 1.0f && f32[1] == 0.0f && signbit(f32[1]));
    assert(isnan(f32[2]) && isinf(f32[3]));
    unsigned char iq4_row[18] = {0};
    half_bytes(iq4_row, 0x3800); /* F16 scale 0.5. */
    iq4_row[2] = 0xf0; /* Low nibble -127, high nibble 113. */
    assert(lie_weight_decode_f32(LIE_WEIGHT_IQ4_NL, iq4_row, 18, 32, f32, 32) == LIE_WEIGHT_OK);
    assert(f32[0] == -63.5f && f32[16] == 56.5f);
    assert(lie_weight_decode_f32(LIE_WEIGHT_IQ4_NL, iq4_row, 18, 32, f32, 31) == LIE_WEIGHT_BUFFER_SMALL);
    assert(lie_weight_decode_f32(LIE_WEIGHT_IQ4_NL, iq4_row, 18, 32,
                                  (float *)iq4_row, 32) == LIE_WEIGHT_INVALID);
    printf("Weight decode: %zu finite F16 values, %zu Q8 values, atomic refusals PASS (NOT-INFERENCE)\n", checked, quantized);
    return 0;
}
