/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_VISION_RESIZE_H
#define LIE_QWEN_VISION_RESIZE_H

#include "lie/status.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Original Qwen uint8 bicubic preparation. The caller owns input and output;
 * no image or encoder state is retained by these functions. */
lie_status lie_qwen_vision_resize_shape(uint32_t input_width,
    uint32_t input_height, size_t input_bytes, uint32_t *output_width,
    uint32_t *output_height, lie_error *error);

lie_status lie_qwen_vision_resize_pixels(const uint8_t *input,
    uint32_t input_width, uint32_t input_height, uint8_t *output,
    uint32_t output_width, uint32_t output_height, lie_error *error);

#ifdef __cplusplus
}
#endif
#endif
