/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_VISION_IDENTITY_H
#define LIE_QWEN_VISION_IDENTITY_H
#include "lie/qwen_vision_layout.h"
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct lie_qwen_vision_identity lie_qwen_vision_identity;

/* The original Qwen image-prefix hash. The caller owns the handle; each
 * appended image returns its cumulative prefix digest without ending it. */
lie_status lie_qwen_vision_identity_open(const char *encoder, size_t encoder_bytes,
    lie_qwen_vision_identity **out, lie_error *error);
lie_status lie_qwen_vision_identity_append(lie_qwen_vision_identity *identity,
    lie_qwen_image_grid grid, const uint8_t *pixels, size_t pixel_bytes,
    uint8_t prefix[32], lie_error *error);
lie_status lie_qwen_vision_identity_digest(const lie_qwen_vision_identity *identity,
    uint8_t out[32], lie_error *error);
void lie_qwen_vision_identity_close(lie_qwen_vision_identity **identity);

#ifdef __cplusplus
}
#endif
#endif
