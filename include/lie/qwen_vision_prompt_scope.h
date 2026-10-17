/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_VISION_PROMPT_SCOPE_H
#define LIE_QWEN_VISION_PROMPT_SCOPE_H
#include "lie/qwen_vision_layout.h"
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Request-owned physical tokens, ordered image grids, identities and RGB8. */
typedef struct lie_qwen_vision_prompt_scope lie_qwen_vision_prompt_scope;
/* Temporary decode/orientation/resize buffers. A successful append transfers
 * exactly the selected slot to the request scope without copying RGB8. */
typedef struct lie_qwen_vision_rgb_staging {
    uint8_t *slots[2];
    size_t bytes[2];
} lie_qwen_vision_rgb_staging;
uint8_t *lie_qwen_vision_rgb_allocate(void *, unsigned slot, size_t bytes);
void lie_qwen_vision_rgb_staging_close(lie_qwen_vision_rgb_staging *);
lie_status lie_qwen_vision_prompt_scope_open(lie_qwen_vision_prompt_scope **,
                                             lie_error *);
/* Append physical token IDs in rendered order. The view is invalidated by the
 * next append and remains borrowed from the scope after completion. */
lie_status lie_qwen_vision_prompt_scope_add_tokens(lie_qwen_vision_prompt_scope *,
    const uint32_t *tokens, size_t count, lie_error *);
lie_status lie_qwen_vision_prompt_scope_repeat_token(lie_qwen_vision_prompt_scope *,
    uint32_t token, size_t count, lie_error *);
lie_status lie_qwen_vision_prompt_scope_tokens(const lie_qwen_vision_prompt_scope *,
    const uint32_t **tokens, size_t *count, lie_error *);
/* Grids borrow the scope. A later image append invalidates the view; after
 * completion it remains valid until scope close. */
lie_status lie_qwen_vision_prompt_scope_grids(const lie_qwen_vision_prompt_scope *,
    const lie_qwen_image_grid **grids, size_t *count, lie_error *);
lie_status lie_qwen_vision_prompt_scope_append(lie_qwen_vision_prompt_scope *,
    lie_qwen_image_grid, const uint8_t prefix_identity[32], lie_error *);
lie_status lie_qwen_vision_prompt_scope_append_rgb(lie_qwen_vision_prompt_scope *,
    lie_qwen_image_grid, const uint8_t prefix_identity[32],
    lie_qwen_vision_rgb_staging *, unsigned slot, uint32_t width,
    uint32_t height, lie_error *);
/* Borrowed view remains valid until scope close. */
lie_status lie_qwen_vision_prompt_scope_rgb(const lie_qwen_vision_prompt_scope *,
    size_t index, const uint8_t **pixels, size_t *bytes,
    uint32_t *width, uint32_t *height, lie_error *);
lie_status lie_qwen_vision_prompt_scope_complete(lie_qwen_vision_prompt_scope *,
    const uint8_t full_identity[32], lie_error *);
/* Empty prefix has no image identity. Returned bytes borrow the owner. */
lie_status lie_qwen_vision_prompt_scope_prefix(
    const lie_qwen_vision_prompt_scope *, size_t token_count,
    const uint8_t **identity, size_t *bytes, lie_error *);
lie_status lie_qwen_vision_prompt_scope_full(
    const lie_qwen_vision_prompt_scope *, const uint8_t **identity,
    size_t *bytes, lie_error *);
void lie_qwen_vision_prompt_scope_close(lie_qwen_vision_prompt_scope **);

#ifdef __cplusplus
}
#endif
#endif
