/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN4EXP_NORM_SCALE_H
#define LIE_QWEN4EXP_NORM_SCALE_H
#include "lie/gguf.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_QWEN4EXP_NORM_SCALE_ABI 1u
#define LIE_QWEN4EXP_NORM_SAMPLE_LAYERS 48u

typedef enum {
    LIE_QWEN4EXP_NORM_AROUND_ONE = 1,
    LIE_QWEN4EXP_NORM_CENTERED = 2
} lie_qwen4exp_norm_mode;

/* Decode one source norm vector from its original GGUF F32/F16/BF16/Q8_0
 * bytes. This is startup data preparation, not a model forward. */
lie_status lie_qwen4exp_norm_decode(uint32_t gguf_type, const void *encoded,
    size_t encoded_bytes, size_t elements, float *decoded,
    size_t decoded_capacity, lie_error *);

/* F32 tensor mean used by the storage-format probe. */
lie_status lie_qwen4exp_norm_mean(const float *decoded, size_t elements,
    float *mean, lie_error *);

/* TensorFold classifies storage from the 48 attention HC norm tensor means.
 * The thresholds exactly follow norms_around_one in the pinned source. */
lie_status lie_qwen4exp_norm_classify(const float layer_means[
    LIE_QWEN4EXP_NORM_SAMPLE_LAYERS], lie_qwen4exp_norm_mode *, lie_error *);

/* Produces TensorFold's F32 gamma values. CENTERED adds 1.0f; AROUND_ONE
 * copies the source. Exact in-place conversion is allowed. */
lie_status lie_qwen4exp_norm_prepare(const float *source, size_t elements,
    lie_qwen4exp_norm_mode, float *gamma, size_t gamma_capacity, lie_error *);

#ifdef __cplusplus
}
#endif
#endif
