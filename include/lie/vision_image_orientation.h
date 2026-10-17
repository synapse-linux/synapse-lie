/* SPDX-License-Identifier: MIT */
#ifndef LIE_VISION_IMAGE_ORIENTATION_H
#define LIE_VISION_IMAGE_ORIENTATION_H

#include "lie/status.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Return EXIF orientation 1 when the bounded metadata is absent or invalid.
 * These readers do not decode or validate the complete image file. */
unsigned lie_image_jpeg_orientation(const uint8_t *encoded, size_t bytes);
unsigned lie_image_png_orientation(const uint8_t *encoded, size_t bytes);

/* Transform packed RGB8 into a distinct, caller-owned output of width*height*3
 * bytes. On refusal the destination and output dimensions are unchanged. */
lie_status lie_image_orient_rgb(const uint8_t *source, uint32_t width,
                                uint32_t height, unsigned orientation,
                                uint8_t *destination, size_t capacity,
                                uint32_t *out_width, uint32_t *out_height,
                                lie_error *error);

#ifdef __cplusplus
}
#endif
#endif
