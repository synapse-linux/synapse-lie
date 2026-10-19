/* SPDX-License-Identifier: MIT */
#ifndef LIE_VISION_IMAGE_DECODE_H
#define LIE_VISION_IMAGE_DECODE_H

#include "lie/status.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The callback supplies width*height*3 caller-owned RGB8 bytes. It is called
 * once, after header/dimension checks, and must not throw across the C ABI.
 * The destination may be modified when a later decoder error occurs. Width
 * and height outputs change only on success. PNG/JPEG only, at most 20 MiB
 * encoded and 32 Mi pixels decoded. */
typedef uint8_t *(*lie_image_rgb_allocate)(void *context, size_t bytes);

lie_status lie_image_decode_pixels(const uint8_t *encoded, size_t length,
                                   lie_image_rgb_allocate allocate,
                                   void *context, uint32_t *width,
                                   uint32_t *height, lie_error *error);

#ifdef __cplusplus
}
#endif
#endif
