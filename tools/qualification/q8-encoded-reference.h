/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q8_ENCODED_REFERENCE_H
#define LIE_QUALIFY_Q8_ENCODED_REFERENCE_H
/* Independent, qualification-only FP64 witness for Q8_0 x Q8_1 -> F32.
 * Little-endian encoded bytes, one logical input row, no GPU/runtime types.
 * This is synthetic test arithmetic, never an original-weight CPU forward.
 * Native/candidate bit parity remains a separate required GPU gate.
 * The borrowed spans must designate accessible memory of the stated size. */
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#ifdef __cplusplus
static_assert(CHAR_BIT == 8 && sizeof(float) == 4 && FLT_MANT_DIG == 24 && DBL_MANT_DIG == 53);
#else
_Static_assert(CHAR_BIT == 8 && sizeof(float) == 4 && FLT_MANT_DIG == 24 && DBL_MANT_DIG == 53,
               "Qualification requires binary32/binary64 and eight-bit bytes");
#endif

typedef struct {
    const unsigned char *weights, *input;
    size_t weight_bytes, input_bytes;
    uint32_t k, m, input_stride_blocks;
} lie_q8_reference_view;

typedef struct {
    size_t rows_checked, mismatches;
    double max_abs_error, max_error_over_l1;
} lie_q8_reference_result;

enum lie_q8_reference_status {
    LIE_Q8_REFERENCE_PASS,
    LIE_Q8_REFERENCE_INVALID,
    LIE_Q8_REFERENCE_NONFINITE,
    LIE_Q8_REFERENCE_MISMATCH
};

static inline bool lie_q8_reference_product(size_t a, size_t b, size_t *out) {
    if (!out || (b && a > SIZE_MAX / b)) return false;
    *out = a * b;
    return true;
}

static inline bool lie_q8_reference_geometry(const lie_q8_reference_view *v) {
    size_t blocks, weight_bytes, input_bytes;
    if (!v || !v->weights || !v->input || !v->k || !v->m || v->k % 32 ||
        v->input_stride_blocks < v->k / 32 ||
        !lie_q8_reference_product(v->m, v->k / 32, &blocks) ||
        !lie_q8_reference_product(blocks, 34, &weight_bytes) ||
        !lie_q8_reference_product(v->input_stride_blocks, 36, &input_bytes) ||
        v->weight_bytes < weight_bytes || v->input_bytes < input_bytes ||
        v->weight_bytes > UINTPTR_MAX - (uintptr_t)v->weights ||
        v->input_bytes > UINTPTR_MAX - (uintptr_t)v->input) return false;
    return true;
}

static inline uint16_t lie_q8_reference_u16(const unsigned char *p) {
    return (uint16_t)((unsigned)p[0] | (unsigned)p[1] << 8);
}

static inline bool lie_q8_reference_half(uint16_t bits, double *out) {
    unsigned exponent = (bits >> 10) & 31u, fraction = bits & 1023u;
    if (!out || exponent == 31) return false;
    double magnitude = exponent ? ldexp(1024.0 + fraction, (int)exponent - 25)
                                : ldexp((double)fraction, -24);
    *out = bits & 0x8000u ? -magnitude : magnitude;
    return true;
}

static inline int lie_q8_reference_i8(unsigned char bits) {
    return bits < 128u ? (int)bits : (int)bits - 256;
}

/* The lane/group/reduction structure is deliberately absent from this oracle.
 * Sum every decoded scalar product in physical K order using FP64. The Q8_1
 * auxiliary sum field and padded blocks are not operands of this operator. */
static inline enum lie_q8_reference_status lie_q8_reference_row(
    const lie_q8_reference_view *v, uint32_t row, double *sum, double *l1) {
    if (!sum || !l1 || !lie_q8_reference_geometry(v) || row >= v->m)
        return LIE_Q8_REFERENCE_INVALID;
    double value = 0, absolute = 0;
    size_t blocks = v->k / 32;
    for (size_t group = 0; group < blocks; ++group) {
        const unsigned char *w = v->weights + ((size_t)row * blocks + group) * 34;
        const unsigned char *x = v->input + group * 36;
        double ws, xs;
        if (!lie_q8_reference_half(lie_q8_reference_u16(w), &ws) ||
            !lie_q8_reference_half(lie_q8_reference_u16(x), &xs))
            return LIE_Q8_REFERENCE_NONFINITE;
        double scale = ws * xs;
        for (size_t j = 0; j < 32; ++j) {
            double product = scale * lie_q8_reference_i8(w[2 + j]) *
                                     lie_q8_reference_i8(x[4 + j]);
            value += product;
            absolute += fabs(product);
        }
    }
    if (!isfinite(value) || !isfinite(absolute)) return LIE_Q8_REFERENCE_NONFINITE;
    *sum = value;
    *l1 = absolute;
    return LIE_Q8_REFERENCE_PASS;
}

/* Explicit caller-owned tolerance; no silently widening or sampled rows.
 * Exact count is required, and a required check cannot pass by checking zero
 * elements. Counts and nonfinite values fail independently of bit parity. */
static inline enum lie_q8_reference_status lie_q8_reference_check(
    const lie_q8_reference_view *v, const float *output, size_t count,
    double relative_l1, double absolute, lie_q8_reference_result *result) {
    if (!result) return LIE_Q8_REFERENCE_INVALID;
    const lie_q8_reference_result empty = {0, 0, 0.0, 0.0};
    *result = empty;
    if (!lie_q8_reference_geometry(v) || !output || count != v->m ||
        !isfinite(relative_l1) || !isfinite(absolute) || relative_l1 < 0 ||
        relative_l1 >= 1 || absolute < 0) return LIE_Q8_REFERENCE_INVALID;
    bool nonfinite = false;
    for (uint32_t row = 0; row < v->m; ++row) {
        double expected, l1;
        enum lie_q8_reference_status status = lie_q8_reference_row(v, row, &expected, &l1);
        if (status != LIE_Q8_REFERENCE_PASS) return status;
        ++result->rows_checked;
        double error = fabs((double)output[row] - expected);
        if (!isfinite(error)) {
            nonfinite = true;
            ++result->mismatches;
        } else {
            if (error > result->max_abs_error) result->max_abs_error = error;
            if (l1 > 0 && error / l1 > result->max_error_over_l1)
                result->max_error_over_l1 = error / l1;
            if (error > relative_l1 * l1 + absolute) ++result->mismatches;
        }
    }
    return nonfinite ? LIE_Q8_REFERENCE_NONFINITE :
        result->mismatches ? LIE_Q8_REFERENCE_MISMATCH : LIE_Q8_REFERENCE_PASS;
}

static inline bool lie_q8_reference_parent_bits(const float *a, size_t an,
    const float *b, size_t bn) {
    if (!a || !b || !an || an != bn || an > SIZE_MAX / sizeof(float)) return false;
    for (size_t i = 0; i < an; ++i) {
        uint32_t left, right;
        if (!isfinite(a[i]) || !isfinite(b[i])) return false;
        memcpy(&left, a + i, sizeof left);
        memcpy(&right, b + i, sizeof right);
        if (left != right) return false;
    }
    return true;
}
#endif
