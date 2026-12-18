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
static void word_bytes(unsigned char *p, uint32_t w) {
    p[0] = (unsigned char)w; p[1] = (unsigned char)(w >> 8);
    p[2] = (unsigned char)(w >> 16); p[3] = (unsigned char)(w >> 24);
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
static double bf16_value(uint16_t h) {
    unsigned exponent = (h >> 7) & 255u, mantissa = h & 127u;
    double v = exponent ? ldexp(1.0 + mantissa / 128.0, (int)exponent - 127)
                        : ldexp((double)mantissa, -133);
    return h & 0x8000u ? -v : v;
}
static void exact_f32_and_bf16(void) {
    const int modes[] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
    for (size_t mode = 0; mode < sizeof(modes) / sizeof(modes[0]); ++mode) {
        assert(fesetround(modes[mode]) == 0);
        for (unsigned h = 0; h <= UINT16_MAX; ++h) {
            unsigned char data[4]; uint16_t out = 0xdead;
            half_bytes(data, (uint16_t)h);
            lie_weight_status s = lie_weight_decode_bf16_exact(
                LIE_WEIGHT_ENCODING_BF16, data, 2, 1, &out, 1);
            int finite = (h & 0x7f80u) != 0x7f80u;
            assert(s == (finite ? LIE_WEIGHT_OK : LIE_WEIGHT_NONFINITE));
            assert(out == (finite ? h : 0xdeadu));
            out = 0xdead;
            word_bytes(data, (uint32_t)h << 16);
            s = lie_weight_decode_bf16_exact(LIE_WEIGHT_ENCODING_F32, data, 4, 1, &out, 1);
            assert(s == (finite ? LIE_WEIGHT_OK : LIE_WEIGHT_NONFINITE));
            assert(out == (finite ? h : 0xdeadu));
            /* One binary32 low bit changes the source while remaining finite,
             * including subnormals, signed zero and the largest BF16 values. */
            out = 0xdead;
            word_bytes(data, ((uint32_t)h << 16) | 1u);
            s = lie_weight_decode_bf16_exact(LIE_WEIGHT_ENCODING_F32, data, 4, 1, &out, 1);
            assert(s == (finite ? LIE_WEIGHT_INEXACT : LIE_WEIGHT_NONFINITE));
            assert(out == 0xdeadu);
        }
    }
    assert(fesetround(FE_TONEAREST) == 0);
    /* Late rejection must not publish a rounded or partially written view. */
    unsigned char mixed[12]; uint16_t out[3] = {0xa123, 0xb456, 0xc789};
    const uint16_t saved[3] = {0xa123, 0xb456, 0xc789};
    word_bytes(mixed, 0x3f800000u); word_bytes(mixed + 4, 0x80000000u);
    word_bytes(mixed + 8, 0x3f800001u);
    assert(lie_weight_decode_bf16_exact(LIE_WEIGHT_ENCODING_F32, mixed, 12, 3,
                                      out, 3) == LIE_WEIGHT_INEXACT);
    assert(!memcmp(out, saved, sizeof(out)));
    word_bytes(mixed, 0x3f800001u); word_bytes(mixed + 8, 0x7f800000u);
    assert(lie_weight_decode_bf16_exact(LIE_WEIGHT_ENCODING_F32, mixed, 12, 3,
                                      out, 3) == LIE_WEIGHT_NONFINITE);
    assert(!memcmp(out, saved, sizeof(out)));
    assert(lie_weight_decode_bf16_exact(LIE_WEIGHT_ENCODING_F32, mixed, 11, 3,
                                      out, 3) == LIE_WEIGHT_INVALID);
    assert(lie_weight_decode_bf16_exact(LIE_WEIGHT_ENCODING_F32, mixed, 12, 3,
                                      out, 2) == LIE_WEIGHT_BUFFER_SMALL);
    assert(lie_weight_decode_bf16_exact(LIE_WEIGHT_ENCODING_F16, mixed, 2, 1,
                                      (uint16_t *)mixed, 1) == LIE_WEIGHT_INVALID);
    assert(lie_weight_decode_bf16_exact(LIE_WEIGHT_ENCODING_F32, mixed, 12, SIZE_MAX,
                                      out, 3) == LIE_WEIGHT_INVALID);
}
int main(void) {
    assert(fesetround(FE_TONEAREST) == 0);
    exact_f32_and_bf16();
    unsigned char data[272]; uint16_t out[258];
    unsigned char f32[16];
    const uint32_t f32_bits[] = {0x3f800000u,0x3f808000u,0x3f818000u,0xbf808000u};
    for (size_t i = 0; i < sizeof(f32_bits) / sizeof(f32_bits[0]); ++i)
        word_bytes(f32 + i * 4, f32_bits[i]);
    assert(lie_weight_decode_bf16(LIE_WEIGHT_ENCODING_F32,f32,sizeof(f32),4,out,4)==LIE_WEIGHT_OK);
    assert(out[0]==0x3f80u && out[1]==0x3f80u && out[2]==0x3f82u && out[3]==0xbf80u);
    uint16_t source_bf16[]={0x3f80u,0xbf80u,0x0001u,0x7f7fu};
    unsigned char bf16[sizeof(source_bf16)];
    for(size_t i=0;i<sizeof(source_bf16)/sizeof(source_bf16[0]);++i)
        half_bytes(bf16+i*2,source_bf16[i]);
    assert(lie_weight_decode_bf16(LIE_WEIGHT_ENCODING_BF16,bf16,sizeof(bf16),4,out,4)==LIE_WEIGHT_OK);
    assert(memcmp(out,source_bf16,sizeof(source_bf16))==0);
    out[0]=out[1]=out[2]=out[3]=0xdead;
    word_bytes(f32+8,0x7fc00000u);
    assert(lie_weight_decode_bf16(LIE_WEIGHT_ENCODING_F32,f32,sizeof(f32),4,out,4)==LIE_WEIGHT_NONFINITE);
    for(size_t i=0;i<4;++i)assert(out[i]==0xdeadu);
    half_bytes(bf16+2,0x7f80u);
    assert(lie_weight_decode_bf16(LIE_WEIGHT_ENCODING_BF16,bf16,sizeof(bf16),4,out,4)==LIE_WEIGHT_NONFINITE);
    for(size_t i=0;i<4;++i)assert(out[i]==0xdeadu);
    half_bytes(bf16+2,source_bf16[1]);
    size_t checked = 0;
    for (unsigned h = 0; h <= UINT16_MAX; ++h) {
        half_bytes(data, (uint16_t)h); out[0] = 0xdead;
        lie_weight_status status = lie_weight_decode_bf16(
            LIE_WEIGHT_ENCODING_F16, data, 2, 1, out, 1);
        if ((h & 0x7c00) == 0x7c00) {
            assert(status == LIE_WEIGHT_NONFINITE && out[0] == 0xdead);
        } else {
            assert(status == LIE_WEIGHT_OK);
            assert(out[0] == expected_bf16(half_value((uint16_t)h)));
            ++checked;
        }
        uint16_t exact = 0xdead;
        status = lie_weight_decode_bf16_exact(LIE_WEIGHT_ENCODING_F16, data, 2, 1, &exact, 1);
        if ((h & 0x7c00u) == 0x7c00u) {
            assert(status == LIE_WEIGHT_NONFINITE && exact == 0xdeadu);
        } else {
            double value = half_value((uint16_t)h);
            uint16_t rounded = expected_bf16(value);
            int same = value == bf16_value(rounded);
            assert(status == (same ? LIE_WEIGHT_OK : LIE_WEIGHT_INEXACT));
            assert(exact == (same ? rounded : 0xdeadu));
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
        assert(lie_weight_decode_bf16(LIE_WEIGHT_ENCODING_Q8_0, data, sizeof(data),
            256, out + 1, 256) == LIE_WEIGHT_OK);
        assert(out[0] == 0xbeef && out[257] == 0xbeef);
        int all_exact = 1;
        for (unsigned q = 0; q < 256; ++q) {
            int signed_q = q >= 128 ? (int)q - 256 : (int)q;
            double value = half_value((uint16_t)h) * signed_q;
            assert(out[q + 1] == expected_bf16(value));
            if (value != bf16_value(out[q + 1])) all_exact = 0;
            ++quantized;
        }
        uint16_t exact[258]; memset(exact, 0xa5, sizeof(exact));
        lie_weight_status status = lie_weight_decode_bf16_exact(
            LIE_WEIGHT_ENCODING_Q8_0, data, sizeof(data), 256, exact + 1, 256);
        assert(status == (all_exact ? LIE_WEIGHT_OK : LIE_WEIGHT_INEXACT));
        assert(exact[0] == 0xa5a5u && exact[257] == 0xa5a5u);
        if (all_exact) assert(!memcmp(exact + 1, out + 1, 256 * sizeof(*out)));
        else for (unsigned q = 1; q <= 256; ++q) assert(exact[q] == 0xa5a5u);
    }
    memset(out, 0x55, sizeof(out));
    half_bytes(data + 7 * 34, 0x7c01);
    assert(lie_weight_decode_bf16(LIE_WEIGHT_ENCODING_Q8_0, data, sizeof(data),
        256, out + 1, 256) == LIE_WEIGHT_NONFINITE);
    for (unsigned i = 0; i < 258; ++i) assert(out[i] == 0x5555);
    assert(lie_weight_decode_bf16(LIE_WEIGHT_ENCODING_Q8_0, data, 271, 256, out, 258) == LIE_WEIGHT_INVALID);
    assert(lie_weight_decode_bf16(LIE_WEIGHT_ENCODING_Q8_0, data, 272, 255, out, 258) == LIE_WEIGHT_INVALID);
    assert(lie_weight_decode_bf16(LIE_WEIGHT_ENCODING_Q8_0, data, 272, 256, out, 255) == LIE_WEIGHT_BUFFER_SMALL);
    assert(lie_weight_decode_bf16(LIE_WEIGHT_ENCODING_F16, data, 2, 1, (uint16_t *)data, 1) == LIE_WEIGHT_INVALID);
    assert(lie_weight_decode_bf16(LIE_WEIGHT_ENCODING_F16, data, 2, SIZE_MAX, out, 258) == LIE_WEIGHT_INVALID);
    assert(lie_weight_decode_bf16((lie_weight_encoding)99, data, 2, 1, out, 1) == LIE_WEIGHT_INVALID);
    assert(lie_weight_decode_bf16(LIE_WEIGHT_ENCODING_F16, NULL, 2, 1, out, 1) == LIE_WEIGHT_INVALID);
    assert(lie_weight_decode_bf16(LIE_WEIGHT_ENCODING_F16, data, 2, 1, NULL, 1) == LIE_WEIGHT_INVALID);
    assert(lie_weight_decode_bf16(LIE_WEIGHT_ENCODING_F16, data, 0, 0, out, 258) == LIE_WEIGHT_INVALID);
    assert(lie_weight_decode_bf16(LIE_WEIGHT_ENCODING_F32,f32,15,4,out,4)==LIE_WEIGHT_INVALID);
    assert(lie_weight_decode_bf16(LIE_WEIGHT_ENCODING_F32,f32,sizeof(f32),4,out,3)==LIE_WEIGHT_BUFFER_SMALL);
    assert(lie_weight_decode_bf16(LIE_WEIGHT_ENCODING_F32,f32,sizeof(f32),SIZE_MAX,out,258)==LIE_WEIGHT_INVALID);
    assert(lie_weight_decode_bf16(LIE_WEIGHT_ENCODING_BF16,bf16,7,4,out,4)==LIE_WEIGHT_INVALID);
    size_t row_bytes = 0;
    assert(lie_weight_row_bytes(LIE_WEIGHT_ENCODING_BF16, 4, &row_bytes) == LIE_WEIGHT_OK && row_bytes == 8);
    assert(lie_weight_row_bytes(LIE_WEIGHT_ENCODING_IQ4_NL, 32, &row_bytes) == LIE_WEIGHT_OK && row_bytes == 18);
    assert(lie_weight_row_bytes(LIE_WEIGHT_ENCODING_IQ4_NL, 31, &row_bytes) == LIE_WEIGHT_INVALID);
    const unsigned char bf16_row[8] = {0x80, 0x3f, 0x00, 0x80, 0xc0, 0x7f, 0x80, 0x7f};
    float expanded_row[32] = {0};
    assert(lie_weight_decode_f32(LIE_WEIGHT_ENCODING_BF16, bf16_row, 8, 4, expanded_row, 32) == LIE_WEIGHT_OK);
    assert(expanded_row[0] == 1.0f && expanded_row[1] == 0.0f && signbit(expanded_row[1]));
    assert(isnan(expanded_row[2]) && isinf(expanded_row[3]));
    unsigned char iq4_row[18] = {0};
    half_bytes(iq4_row, 0x3800); /* F16 scale 0.5. */
    iq4_row[2] = 0xf0; /* Low nibble -127, high nibble 113. */
    assert(lie_weight_decode_f32(LIE_WEIGHT_ENCODING_IQ4_NL, iq4_row, 18, 32, expanded_row, 32) == LIE_WEIGHT_OK);
    assert(expanded_row[0] == -63.5f && expanded_row[16] == 56.5f);
    assert(lie_weight_decode_f32(LIE_WEIGHT_ENCODING_IQ4_NL, iq4_row, 18, 32, expanded_row, 31) == LIE_WEIGHT_BUFFER_SMALL);
    assert(lie_weight_decode_f32(LIE_WEIGHT_ENCODING_IQ4_NL, iq4_row, 18, 32,
                                  (float *)iq4_row, 32) == LIE_WEIGHT_INVALID);
    printf("Weight decode: %zu finite F16 values, %zu Q8 values, exact BF16/F32 in four rounding modes, atomic refusals PASS (NOT-INFERENCE)\n", checked, quantized);
    return 0;
}
