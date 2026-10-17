/* SPDX-License-Identifier: MIT */
#include "lie/qwen_vision_prompt_plan.h"
#include <limits.h>
#include <stdio.h>
#include <string.h>

static lie_status fail(lie_error *error, const char *message) {
    if (error) snprintf(error->message, sizeof(error->message), "%s", message);
    return LIE_INVALID;
}

lie_status lie_qwen_vision_prompt_plan_init(lie_qwen_vision_prompt_plan *plan,
    const char *rendered, size_t rendered_bytes, const size_t *offsets,
    size_t image_count, size_t stable_prefix_bytes, uint32_t max_context,
    lie_error *error) {
    if (!plan || (!rendered && rendered_bytes) || (!offsets && image_count) ||
        stable_prefix_bytes > rendered_bytes || max_context > INT32_MAX ||
        image_count > LIE_QWEN_VISION_MAX_GRIDS)
        return fail(error, "invalid rendered vision prompt");
    *plan = (lie_qwen_vision_prompt_plan){rendered, rendered_bytes, offsets,
        image_count, stable_prefix_bytes, 0, 0, 0, max_context};
    return LIE_OK;
}

lie_status lie_qwen_vision_prompt_plan_before_image(
    lie_qwen_vision_prompt_plan *plan, size_t image_index,
    size_t *text_offset, size_t *text_bytes, lie_error *error) {
    static const char marker[] = "<|image_pad|>";
    if (!plan || !text_offset || !text_bytes || image_index != plan->next_image ||
        image_index >= plan->image_count ||
        plan->offsets[image_index] < plan->cursor ||
        plan->offsets[image_index] > plan->rendered_bytes ||
        sizeof(marker) - 1 > plan->rendered_bytes - plan->offsets[image_index] ||
        memcmp(plan->rendered + plan->offsets[image_index], marker,
            sizeof(marker) - 1) != 0)
        return fail(error, "image rendering lost a part");
    *text_offset = plan->cursor;
    *text_bytes = plan->offsets[image_index] - plan->cursor;
    plan->cursor = plan->offsets[image_index] + sizeof(marker) - 1;
    ++plan->next_image;
    return LIE_OK;
}

lie_status lie_qwen_vision_prompt_plan_add_text(
    lie_qwen_vision_prompt_plan *plan, size_t token_count, lie_error *error) {
    if (!plan || plan->token_count > plan->max_context ||
        token_count > plan->max_context - plan->token_count)
        return fail(error, "prompt exceeds the token context");
    plan->token_count += token_count;
    return LIE_OK;
}

lie_status lie_qwen_vision_prompt_plan_add_image(
    lie_qwen_vision_prompt_plan *plan, uint32_t width, uint32_t height,
    lie_qwen_image_grid *grid, size_t *image_tokens, lie_error *error) {
    if (!plan || !grid || !image_tokens || !width || !height ||
        width % 32u || height % 32u || plan->token_count > plan->max_context)
        return fail(error, "invalid image position layout");
    const uint64_t count = (uint64_t)(width / 32u) * (height / 32u);
    if (count > plan->max_context - plan->token_count)
        return fail(error, "image tokens exceed model context");
    *grid = (lie_qwen_image_grid){(uint32_t)plan->token_count,
        height / 32u, width / 32u};
    *image_tokens = (size_t)count;
    plan->token_count += (size_t)count;
    return LIE_OK;
}

lie_status lie_qwen_vision_prompt_plan_finish(
    const lie_qwen_vision_prompt_plan *plan, size_t *text_offset,
    size_t *text_bytes, lie_error *error) {
    if (!plan || !text_offset || !text_bytes ||
        plan->next_image != plan->image_count || plan->cursor > plan->rendered_bytes)
        return fail(error, "image rendering has extra parts");
    *text_offset = plan->cursor;
    *text_bytes = plan->rendered_bytes - plan->cursor;
    return LIE_OK;
}

lie_status lie_qwen_vision_prompt_stable_prefix(
    const uint32_t *tokens, size_t token_count, const uint32_t *suffix,
    size_t suffix_count, size_t *stable_prefix_tokens, lie_error *error) {
    if ((!tokens && token_count) || (!suffix && suffix_count) ||
        !stable_prefix_tokens || suffix_count > token_count ||
        (suffix_count && memcmp(tokens + token_count - suffix_count, suffix,
            suffix_count * sizeof(*tokens)) != 0))
        return fail(error, "Qwen stable prefix is not a token boundary");
    *stable_prefix_tokens = token_count - suffix_count;
    return LIE_OK;
}
