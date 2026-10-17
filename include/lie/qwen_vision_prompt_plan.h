/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_VISION_PROMPT_PLAN_H
#define LIE_QWEN_VISION_PROMPT_PLAN_H

#include "lie/qwen_vision_layout.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Borrowed render and offsets remain valid until finish. This is the C17
 * placement policy; the tokenizer and decoded RGB buffers remain caller-owned. */
typedef struct lie_qwen_vision_prompt_plan {
    const char *rendered;
    size_t rendered_bytes;
    const size_t *offsets;
    size_t image_count;
    size_t stable_prefix_bytes;
    size_t cursor;
    size_t next_image;
    size_t token_count;
    uint32_t max_context;
} lie_qwen_vision_prompt_plan;

lie_status lie_qwen_vision_prompt_plan_init(lie_qwen_vision_prompt_plan *,
    const char *rendered, size_t rendered_bytes, const size_t *offsets,
    size_t image_count, size_t stable_prefix_bytes, uint32_t max_context,
    lie_error *);
lie_status lie_qwen_vision_prompt_plan_before_image(
    lie_qwen_vision_prompt_plan *, size_t image_index, size_t *text_offset,
    size_t *text_bytes, lie_error *);
lie_status lie_qwen_vision_prompt_plan_add_text(
    lie_qwen_vision_prompt_plan *, size_t token_count, lie_error *);
lie_status lie_qwen_vision_prompt_plan_add_image(
    lie_qwen_vision_prompt_plan *, uint32_t width, uint32_t height,
    lie_qwen_image_grid *grid, size_t *image_tokens, lie_error *);
lie_status lie_qwen_vision_prompt_plan_finish(
    const lie_qwen_vision_prompt_plan *, size_t *text_offset,
    size_t *text_bytes, lie_error *);
/* The caller tokenizes the suffix independently; the C17 policy verifies
 * that the stable boundary is a physical token boundary. */
lie_status lie_qwen_vision_prompt_stable_prefix(
    const uint32_t *tokens, size_t token_count, const uint32_t *suffix,
    size_t suffix_count, size_t *stable_prefix_tokens, lie_error *);

#ifdef __cplusplus
}
#endif
#endif
