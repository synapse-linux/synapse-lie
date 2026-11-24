/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_QWEN_F32_STACK_ORACLE_H
#define LIE_QUAL_QWEN_F32_STACK_ORACLE_H
/* Qualification-only CPU reference for isolated projection fixtures. This is
 * not a model executor. Device execution and loaded-image proof are separate. */
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#ifdef __FAST_MATH__
#error "The original-F32 qualification oracle requires finite/IEEE checks"
#endif
#if defined(__cplusplus)
static_assert(FLT_RADIX == 2 && FLT_MANT_DIG == 24 &&
              sizeof(float) == sizeof(uint32_t), "IEEE F32 fixture required");
#else
_Static_assert(FLT_RADIX == 2 && FLT_MANT_DIG == 24 &&
               sizeof(float) == sizeof(uint32_t), "IEEE F32 fixture required");
#endif

typedef struct {
    size_t outputs, mismatches, nonfinite, exact_basis_checks;
    double maximum_absolute_error, maximum_bound_ratio;
} lie_qual_f32_stack_errors;

static inline bool lie_qual_f32_stack_geometry(size_t m, size_t k, size_t rows) {
    return m > 0 && m <= 513 && k > 0 && k <= 2560 &&
           rows > 0 && rows <= 2048;
}

/* Three changed-input epochs: exact basis; dense asymmetric small batches or
 * two sparse terms at full prefill; another exact basis. The two basis epochs
 * jointly cover all K columns at rows2048/K2560. They cannot hide F16
 * underflow behind a global absolute-error floor. */
static inline size_t lie_qual_f32_stack_column(size_t row, size_t k,
                                             unsigned epoch) {
    return (row + (epoch == 2 ? 1024u : 0u)) % k;
}

static inline float lie_qual_f32_stack_value(size_t row, size_t col, size_t k,
                                            size_t rows, unsigned epoch) {
    if (epoch != 1)
        return col == lie_qual_f32_stack_column(row, k, epoch) ? 1.0f : 0.0f;
    if (rows > 32) {
        size_t a = row % k, b = (row + k / 2) % k;
        /* Deliberately not representable in F16. The two-term bound can
         * distinguish hidden activation narrowing at full prefill as well. */
        return (col == a ? 0x1.002002p0f : 0.0f) +
               (col == b ? -0x1.002002p-2f : 0.0f);
    }
    /* One non-half-exact sparse row discriminates input precision without
     * hiding the error in a K-wide absolute-sum bound. Other rows exercise
     * dense asymmetric F32 mantissas instead of half-exact integer fractions. */
    if (row == 0) return col == 0 ? 0x1.002002p0f : 0.0f;
    uint32_t bits = (uint32_t)(row + 1) * UINT32_C(2654435761) ^
                    (uint32_t)(col + 7) * UINT32_C(2246822519);
    bits = (bits & UINT32_C(0x807fffff)) | UINT32_C(0x3f000000);
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static inline bool lie_qual_f32_stack_input(float *input, size_t m, size_t k,
                                           size_t rows, unsigned epoch) {
    if (!input || epoch > 2 || !lie_qual_f32_stack_geometry(m, k, rows))
        return false;
    for (size_t row = 0; row < rows; ++row)
        for (size_t col = 0; col < k; ++col)
            input[row * k + col] =
                lie_qual_f32_stack_value(row, col, k, rows, epoch);
    return true;
}

/* Every output is checked. Reference is optional full retained FP64 output.
 * FP32 forward-error bounds use original F32 values, not a narrowed parent.
 * Basis epochs are exact independently of any relative/absolute tolerance.
 * Their input has one literal1 and otherwise0, so the required output is the
 * original stored F32 coefficient, including small nonzero coefficients. */
static inline bool lie_qual_f32_stack_check(
    const float *weights, const float *input, const float *actual,
    size_t m, size_t k, size_t rows, unsigned epoch, double *reference,
    lie_qual_f32_stack_errors *summary) {
    if (!weights || !input || !actual || !summary || epoch > 2 ||
        !lie_qual_f32_stack_geometry(m, k, rows)) return false;
    *summary = (lie_qual_f32_stack_errors){0};
    for (size_t i = 0; i < m * k; ++i)
        if (!isfinite(weights[i])) return false;
    /* Validate the supplied input as well as output layout. A different input
     * must not accidentally be accepted against this fixture's reference. */
    for (size_t t = 0; t < rows; ++t)
        for (size_t j = 0; j < k; ++j)
            if (input[t * k + j] !=
                lie_qual_f32_stack_value(t, j, k, rows, epoch)) return false;
    for (size_t t = 0; t < rows; ++t) {
        for (size_t i = 0; i < m; ++i) {
            double sum = 0.0, absolute = 0.0;
            size_t terms = 0;
            if (epoch != 1) {
                sum = weights[i * k + lie_qual_f32_stack_column(t, k, epoch)];
                absolute = fabs(sum);
                terms = 1;
                ++summary->exact_basis_checks;
            } else if (rows > 32) {
                /* O(M*N), not a CPU full-prefill forward. These fixtures have
                 * at most two nonzero input columns per row. */
                size_t a = t % k, b = (t + k / 2) % k;
                double x = (double)weights[i * k + a] * input[t * k + a];
                sum = x; absolute = fabs(x); terms = 1;
                if (b != a) {
                    x = (double)weights[i * k + b] * input[t * k + b];
                    sum += x; absolute += fabs(x); ++terms;
                }
            } else {
                for (size_t j = 0; j < k; ++j) {
                    double x = (double)weights[i * k + j] * input[t * k + j];
                    sum += x; absolute += fabs(x);
                    terms += input[t * k + j] != 0.0f;
                }
            }
            size_t index = t * m + i;
            if (reference) reference[index] = sum;
            ++summary->outputs;
            double difference = fabs((double)actual[index] - sum);
            double ops = (double)(2 * terms + 1), u = 0x1p-24;
            double bound = ops * u / (1.0 - ops * u) * absolute +
                           4.0 * FLT_TRUE_MIN;
            bool finite = isfinite(actual[index]) && isfinite(sum);
            bool valid = finite && (epoch != 1 ? actual[index] == (float)sum
                                               : difference <= bound);
            if (!finite) ++summary->nonfinite;
            if (!valid) ++summary->mismatches;
            if (finite && difference > summary->maximum_absolute_error)
                summary->maximum_absolute_error = difference;
            double ratio = finite && bound > 0 ? difference / bound : 0;
            if (ratio > summary->maximum_bound_ratio)
                summary->maximum_bound_ratio = ratio;
        }
    }
    return summary->mismatches == 0;
}
#endif
