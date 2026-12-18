/* SPDX-License-Identifier: MIT */
#include "lie/weight_decode.h"
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <string.h>

_Static_assert(sizeof(float) == 4 && FLT_RADIX == 2 && FLT_MANT_DIG == 24 &&
               FLT_MAX_EXP == 128, "IEEE binary32 is required");

static uint16_t read_half(const unsigned char *p) {
    return (uint16_t)((uint16_t)p[0] | (uint16_t)p[1] << 8);
}

static uint32_t read_word(const unsigned char *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 |
           (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static float half_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exponent = (h >> 10) & 31u, fraction = h & 1023u, bits;
    if (exponent == 31) {
        bits = sign | 0x7f800000u | fraction << 13;
    } else if (exponent) {
        bits = sign | (exponent + 112u) << 23 | fraction << 13;
    } else if (!fraction) {
        bits = sign;
    } else {
        int shift = 0;
        while (!(fraction & 1024u)) { fraction <<= 1; ++shift; }
        bits = sign | (uint32_t)(113 - shift) << 23 |
               (fraction & 1023u) << 13;
    }
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static uint16_t bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return (uint16_t)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

/* DS4 Engram e4m3_e8m0_32_row264, pinned at antirez/ds4 b3f50180.
 * Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE.
 * The lookup contains only format values, independent of model weights. */
enum { E4M3_ROW_ELEMENTS = 256, E4M3_ROW_BYTES = 264 };
static uint16_t e4m3_bf16[256][256];
static pthread_once_t e4m3_once = PTHREAD_ONCE_INIT;

static void init_e4m3(void) {
    for (unsigned scale = 0; scale < 256; ++scale) {
        for (unsigned code = 0; code < 256; ++code) {
            uint16_t packed = UINT16_MAX;
            if (scale != 255 && (code & 127u) != 127u) {
                int exponent = (int)((code >> 3) & 15u);
                unsigned mantissa = code & 7u;
                float magnitude = exponent ? ldexpf((float)(8u + mantissa), exponent - 10)
                                           : ldexpf((float)mantissa, -9);
                float value = code & 128u ? -magnitude : magnitude;
                packed = bf16(ldexpf(value, (int)scale - 127));
                if ((packed & 0x7f80u) == 0x7f80u)
                    packed = UINT16_MAX;
            }
            e4m3_bf16[scale][code] = packed;
        }
    }
}

static lie_weight_status decode_e4m3_row(const unsigned char *row, float *out) {
    pthread_once(&e4m3_once, init_e4m3);
    uint16_t packed[E4M3_ROW_ELEMENTS];
    for (size_t i = 0; i < E4M3_ROW_ELEMENTS; ++i) {
        packed[i] = e4m3_bf16[row[E4M3_ROW_ELEMENTS + i / 32]][row[i]];
        if (packed[i] == UINT16_MAX)
            return LIE_WEIGHT_NONFINITE;
    }
    for (size_t i = 0; i < E4M3_ROW_ELEMENTS; ++i) {
        uint32_t bits = (uint32_t)packed[i] << 16;
        memcpy(out + i, &bits, sizeof(bits));
    }
    return LIE_WEIGHT_OK;
}

static int exact_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return (bits & 0xffffu) == 0;
}

static lie_weight_status decode_bf16(lie_weight_encoding encoding,
    const void *source, size_t source_bytes, size_t count,
    uint16_t *output, size_t output_capacity, int require_exact) {
    if (!source || !output || !count || count > SIZE_MAX / sizeof(*output))
        return LIE_WEIGHT_INVALID;
    size_t bytes;
    if (encoding == LIE_WEIGHT_ENCODING_F16 ||
        encoding == LIE_WEIGHT_ENCODING_BF16) {
        bytes = count * 2;
    } else if (encoding == LIE_WEIGHT_ENCODING_F32) {
        if (count > SIZE_MAX / 4) return LIE_WEIGHT_INVALID;
        bytes = count * 4;
    } else if (encoding == LIE_WEIGHT_ENCODING_Q8_0) {
        if (count % 32 || count / 32 > SIZE_MAX / 34)
            return LIE_WEIGHT_INVALID;
        bytes = count / 32 * 34;
    } else {
        return LIE_WEIGHT_INVALID;
    }
    if (source_bytes != bytes) return LIE_WEIGHT_INVALID;
    if (output_capacity < count) return LIE_WEIGHT_BUFFER_SMALL;
    uintptr_t begin = (uintptr_t)source, end = (uintptr_t)output;
    size_t output_bytes = count * sizeof(*output);
    if (bytes > UINTPTR_MAX - begin || output_bytes > UINTPTR_MAX - end ||
        (begin < end + output_bytes && end < begin + bytes))
        return LIE_WEIGHT_INVALID;
    const unsigned char *input = source;
    if (encoding == LIE_WEIGHT_ENCODING_F16) {
        for (size_t i = 0; i < count; ++i)
            if ((read_half(input + i * 2) & 0x7c00u) == 0x7c00u)
                return LIE_WEIGHT_NONFINITE;
    } else if (encoding == LIE_WEIGHT_ENCODING_BF16) {
        for (size_t i = 0; i < count; ++i)
            if ((read_half(input + i * 2) & 0x7f80u) == 0x7f80u)
                return LIE_WEIGHT_NONFINITE;
    } else if (encoding == LIE_WEIGHT_ENCODING_F32) {
        for (size_t i = 0; i < count; ++i)
            if ((read_word(input + i * 4) & 0x7f800000u) == 0x7f800000u)
                return LIE_WEIGHT_NONFINITE;
    } else {
        for (size_t block = 0; block < count / 32; ++block)
            if ((read_half(input + block * 34) & 0x7c00u) == 0x7c00u)
                return LIE_WEIGHT_NONFINITE;
    }
    /* A finite F16 scale times an int8 fits exactly in binary32. Check the
     * whole source before writing a BF16 weight view. */
    if (require_exact && encoding == LIE_WEIGHT_ENCODING_F32) {
        for (size_t i = 0; i < count; ++i)
            if (read_word(input + i * 4) & 0xffffu)
                return LIE_WEIGHT_INEXACT;
    } else if (require_exact && encoding == LIE_WEIGHT_ENCODING_F16) {
        for (size_t i = 0; i < count; ++i)
            if (!exact_bf16(half_float(read_half(input + i * 2))))
                return LIE_WEIGHT_INEXACT;
    } else if (require_exact && encoding == LIE_WEIGHT_ENCODING_Q8_0) {
        for (size_t block = 0; block < count / 32; ++block) {
            const unsigned char *p = input + block * 34;
            const float scale = half_float(read_half(p));
            for (size_t j = 0; j < 32; ++j) {
                int value = p[2 + j];
                if (value >= 128) value -= 256;
                if (!exact_bf16(scale * (float)value))
                    return LIE_WEIGHT_INEXACT;
            }
        }
    }
    if (encoding == LIE_WEIGHT_ENCODING_F16) {
        for (size_t i = 0; i < count; ++i)
            output[i] = bf16(half_float(read_half(input + i * 2)));
    } else if (encoding == LIE_WEIGHT_ENCODING_BF16) {
        for (size_t i = 0; i < count; ++i)
            output[i] = read_half(input + i * 2);
    } else if (encoding == LIE_WEIGHT_ENCODING_F32) {
        for (size_t i = 0; i < count; ++i) {
            float value;
            uint32_t bits = read_word(input + i * 4);
            memcpy(&value, &bits, sizeof(value));
            output[i] = bf16(value);
        }
    } else {
        for (size_t block = 0; block < count / 32; ++block) {
            const unsigned char *p = input + block * 34;
            float scale = half_float(read_half(p));
            for (size_t j = 0; j < 32; ++j) {
                int value = p[2 + j];
                if (value >= 128) value -= 256;
                output[block * 32 + j] = bf16(scale * (float)value);
            }
        }
    }
    return LIE_WEIGHT_OK;
}

lie_weight_status lie_weight_decode_bf16(lie_weight_encoding encoding,
    const void *source, size_t source_bytes, size_t count,
    uint16_t *output, size_t output_capacity) {
    return decode_bf16(encoding, source, source_bytes, count,
                       output, output_capacity, 0);
}

lie_weight_status lie_weight_decode_bf16_exact(lie_weight_encoding encoding,
    const void *source, size_t source_bytes, size_t count,
    uint16_t *output, size_t output_capacity) {
    return decode_bf16(encoding, source, source_bytes, count,
                       output, output_capacity, 1);
}

lie_weight_status lie_weight_row_bytes(lie_weight_encoding format, size_t n, size_t *bytes) {
    if (!n || !bytes) return LIE_WEIGHT_INVALID;
    size_t result;
    if ((format == LIE_WEIGHT_ENCODING_BF16 || format == LIE_WEIGHT_ENCODING_F16) && n <= SIZE_MAX / 2) result = n * 2;
    else if (format == LIE_WEIGHT_ENCODING_F32 && n <= SIZE_MAX / 4) result = n * 4;
    else if (format == LIE_WEIGHT_ENCODING_Q8_0 && n % 32 == 0 && n / 32 <= SIZE_MAX / 34)
        result = n / 32 * 34;
    else if (format == LIE_WEIGHT_ENCODING_IQ4_NL && n % 32 == 0 && n / 32 <= SIZE_MAX / 18)
        result = n / 32 * 18;
    else if (format == LIE_WEIGHT_ENCODING_E4M3_E8M0_ROW264 && n == E4M3_ROW_ELEMENTS)
        result = E4M3_ROW_BYTES;
    else return LIE_WEIGHT_INVALID;
    *bytes = result; return LIE_WEIGHT_OK;
}
lie_weight_status lie_weight_decode_f32(lie_weight_encoding format, const void *source,
    size_t bytes, size_t n, float *out, size_t capacity) {
    size_t expected;
    if (!source || !out || n > SIZE_MAX / sizeof(*out) ||
        lie_weight_row_bytes(format, n, &expected) != LIE_WEIGHT_OK || bytes != expected)
        return LIE_WEIGHT_INVALID;
    if (capacity < n) return LIE_WEIGHT_BUFFER_SMALL;
    uintptr_t a = (uintptr_t)source, b = (uintptr_t)out; size_t output_bytes = n * sizeof(*out);
    if (bytes > UINTPTR_MAX - a || output_bytes > UINTPTR_MAX - b ||
        (a < b + output_bytes && b < a + bytes)) return LIE_WEIGHT_INVALID;
    const unsigned char *p = source;
    if (format == LIE_WEIGHT_ENCODING_F32) {
        for (size_t i = 0; i < n; ++i) {
            uint32_t bits = (uint32_t)p[i * 4] | (uint32_t)p[i * 4 + 1] << 8 |
                (uint32_t)p[i * 4 + 2] << 16 | (uint32_t)p[i * 4 + 3] << 24;
            memcpy(out + i, &bits, sizeof(bits));
        }
    } else if (format == LIE_WEIGHT_ENCODING_F16) {
        for (size_t i = 0; i < n; ++i)
            out[i] = half_float(read_half(p + i * 2));
    } else if (format == LIE_WEIGHT_ENCODING_Q8_0) {
        for (size_t block = 0; block < n / 32; ++block) {
            const unsigned char *q = p + block * 34;
            float scale = half_float(read_half(q));
            for (size_t j = 0; j < 32; ++j) {
                int value = q[2 + j];
                if (value >= 128) value -= 256;
                out[block * 32 + j] = scale * (float)value;
            }
        }
    } else if (format == LIE_WEIGHT_ENCODING_BF16) {
        for (size_t i = 0; i < n; ++i) {
            uint32_t bits = (uint32_t)read_half(p + i * 2) << 16;
            memcpy(out + i, &bits, sizeof(bits));
        }
    } else if (format == LIE_WEIGHT_ENCODING_E4M3_E8M0_ROW264) {
        return decode_e4m3_row(p, out);
    } else {
        /* GGML IQ4_NL codebook, same order and FP32 multiply as the pinned codec. */
        static const int8_t values[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        for (size_t block = 0; block < n / 32; ++block) {
            const unsigned char *q = p + block * 18; float scale = half_float(read_half(q));
            for (size_t j = 0; j < 16; ++j) {
                out[block * 32 + j] = scale * (float)values[q[2+j] & 15];
                out[block * 32 + 16 + j] = scale * (float)values[q[2+j] >> 4];
            }
        }
    }
    return LIE_WEIGHT_OK;
}
