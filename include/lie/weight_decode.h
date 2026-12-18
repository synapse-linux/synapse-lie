/* SPDX-License-Identifier: MIT */
#ifndef LIE_WEIGHT_DECODE_H
#define LIE_WEIGHT_DECODE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_WEIGHT_DECODE_ABI 2u
typedef enum { LIE_WEIGHT_ENCODING_F16, LIE_WEIGHT_ENCODING_Q8_0,
               LIE_WEIGHT_ENCODING_BF16, LIE_WEIGHT_ENCODING_IQ4_NL,
               LIE_WEIGHT_ENCODING_F32,
               LIE_WEIGHT_ENCODING_E4M3_E8M0_ROW264 } lie_weight_encoding;
typedef enum {
    LIE_WEIGHT_OK, LIE_WEIGHT_INVALID, LIE_WEIGHT_BUFFER_SMALL,
    LIE_WEIGHT_NONFINITE, LIE_WEIGHT_INEXACT
} lie_weight_status;
/* Decode little-endian GGUF F32/F16/BF16 or GGML Q8_0 weight bytes to native uint16 BF16
 * codes, rounding to nearest with even ties. Q8_0 uses 32 signed values and
 * one F16 scale per 34-byte block. No allocation, GPU, model forward or file
 * mutation. The caller owns both spans; overlapping spans are refused.
 * Source length must be exact, count nonzero, output capacity >= count.
 * All validation completes before any output write, including finite inputs
 * and Q8_0 scales. This does not recover the unquantized model's original
 * weights. */
lie_weight_status lie_weight_decode_bf16(lie_weight_encoding encoding,
    const void *source, size_t source_bytes, size_t count,
    uint16_t *output, size_t output_capacity);
/* Lossless BF16 view of decoded weights. Inexact or nonfinite values leave
 * the entire destination untouched. Exact signed zeros retain their sign. */
lie_weight_status lie_weight_decode_bf16_exact(lie_weight_encoding encoding,
    const void *source, size_t source_bytes, size_t count,
    uint16_t *output, size_t output_capacity);
/* Expand F32/F16/Q8_0/BF16/IQ4_NL source bytes to F32. BF16 and IQ4_NL retain
 * IEEE special values; consumers that require finite parameters validate them
 * explicitly. E4M3_E8M0_ROW264 expands 256 codes with eight E8M0 scales to
 * F32 holding the reference's BF16-rounded values; invalid codes, scales and
 * overflows fail without writing output. This is byte preparation. Lengths
 * are exact; invalid geometry/overlap refuses before output writes. */
lie_weight_status lie_weight_row_bytes(lie_weight_encoding, size_t elements, size_t *);
lie_weight_status lie_weight_decode_f32(lie_weight_encoding, const void *, size_t bytes,
    size_t elements, float *, size_t capacity);
#ifdef __cplusplus
}
#endif
#endif
