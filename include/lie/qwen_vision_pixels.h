/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_VISION_PIXELS_H
#define LIE_QWEN_VISION_PIXELS_H
#include "lie/status.h"
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Two caller-owned, distinct RGB8 buffers. A later allocation of the same
 * slot may replace earlier data only after that slot is no longer the source.
 * The selected bridge can move the returned buffer to HIP without copying. */
typedef uint8_t *(*lie_qwen_vision_pixels_allocate)(
    void *context, unsigned slot, size_t bytes);
lie_status lie_qwen_vision_pixels_prepare(
    const uint8_t *encoded, size_t encoded_bytes,
    lie_qwen_vision_pixels_allocate allocate, void *context,
    unsigned *result_slot, uint32_t *width, uint32_t *height,
    size_t *pixel_bytes, lie_error *error);

#ifdef __cplusplus
}
#endif
#endif
