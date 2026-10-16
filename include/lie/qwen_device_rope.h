/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_DEVICE_ROPE_H
#define LIE_QWEN_DEVICE_ROPE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
#define LIE_QWEN_ROPE_DEFAULT(value) = value
extern "C" {
#else
#define LIE_QWEN_ROPE_DEFAULT(value)
#endif
/* Borrowed device views. Layout/defaults match the selected Qwen vision
 * binding; the same immutable frequencies apply to physical image axes.
 * C callers use the explicit initializer. No ownership or GPU access here. */
typedef struct lie_qwen_device_rope {
    const int32_t *positions LIE_QWEN_ROPE_DEFAULT(nullptr);
    uint32_t prefix_length LIE_QWEN_ROPE_DEFAULT(0);
    int32_t delta LIE_QWEN_ROPE_DEFAULT(0);
    const float *lie_frequencies LIE_QWEN_ROPE_DEFAULT(nullptr);
    float lie_attention LIE_QWEN_ROPE_DEFAULT(1.0F);
    uint32_t lie_rotary_dim LIE_QWEN_ROPE_DEFAULT(0);
} lie_qwen_device_rope;
static inline lie_qwen_device_rope lie_qwen_device_rope_default(void) {
    lie_qwen_device_rope r={0};r.lie_attention=1.0F;return r;
}
#ifdef __cplusplus
}
#endif
#undef LIE_QWEN_ROPE_DEFAULT
#endif
