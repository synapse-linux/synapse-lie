/* SPDX-License-Identifier: MIT */
#include "lie/qwen_vision_prepare.h"
#include "lie/qwen_vision_identity.h"
#include "lie/qwen_vision_pixels.h"
#include "lie/qwen_vision_prompt_plan.h"
#include <stdio.h>
#include <string.h>

enum { image_token = 248056 };

static lie_status invalid(lie_error *error, const char *message) {
    if (error) snprintf(error->message, sizeof(error->message), "%s", message);
    return LIE_INVALID;
}

static lie_status append_text(const lie_qwen_vision_token_callbacks *tokens,
    lie_qwen_vision_prompt_plan *plan, lie_qwen_vision_prompt_scope *scope,
    const char *text, size_t bytes, lie_error *error) {
    uint32_t *ids = NULL;
    size_t count = 0;
    lie_status status = tokens->encode_alloc(tokens->context, text, bytes,
        &ids, &count, error);
    if (status == LIE_OK && count && !ids)
        status = invalid(error, "vision tokenizer returned no token IDs");
    if (status == LIE_OK) {
        status = lie_qwen_vision_prompt_plan_add_text(plan, count, error);
        if (status != LIE_OK && error)
            snprintf(error->message, sizeof(error->message),
                "prompt exceeds the %u-token context; increase --context or shorten the conversation",
                plan->max_context);
    }
    if (status == LIE_OK)
        status = lie_qwen_vision_prompt_scope_add_tokens(scope, ids, count, error);
    tokens->release_ids(tokens->context, &ids);
    return status;
}

lie_status lie_qwen_vision_prepare_rendered(
    const lie_qwen_vision_prepare_request *request,
    const lie_qwen_vision_token_callbacks *tokens,
    lie_qwen_vision_prepared *out, lie_error *error) {
    if (!request || !tokens || !tokens->encode_alloc || !tokens->release_ids ||
        !out || out->scope ||
        (request->rendered_bytes && !request->rendered) ||
        (request->image_count && !request->images) ||
        (request->encoder_identity_bytes && !request->encoder_identity))
        return invalid(error, "invalid rendered vision prompt");

    const char *rendered = request->rendered ? request->rendered : "";
    lie_qwen_vision_prompt_plan plan = {0};
    lie_status status = lie_qwen_vision_prompt_plan_init(&plan, rendered,
        request->rendered_bytes, request->image_offsets, request->image_count,
        request->stable_prefix_bytes, request->max_context, error);
    if (status != LIE_OK) return status;

    lie_qwen_vision_prompt_scope *scope = NULL;
    lie_qwen_vision_identity *identity = NULL;
    status = lie_qwen_vision_prompt_scope_open(&scope, error);
    if (status != LIE_OK) return status;
    status = lie_qwen_vision_identity_open(request->encoder_identity,
        request->encoder_identity_bytes, &identity, error);
    if (status != LIE_OK) goto done;

    for (size_t index = 0; index < request->image_count; ++index) {
        if (!request->encoder_identity_bytes) {
            status = invalid(error,
                "image input requires the model's matching mmproj");
            goto done;
        }
        size_t text_offset = 0, text_bytes = 0;
        status = lie_qwen_vision_prompt_plan_before_image(&plan, index,
            &text_offset, &text_bytes, error);
        if (status != LIE_OK) goto done;
        status = append_text(tokens, &plan, scope, rendered + text_offset,
            text_bytes, error);
        if (status != LIE_OK) goto done;

        lie_qwen_vision_rgb_staging rgb = {0};
        unsigned slot = 0;
        uint32_t width = 0, height = 0;
        size_t pixel_bytes = 0;
        const lie_image_input *image = &request->images[index];
        status = lie_qwen_vision_pixels_prepare(image->data, image->bytes,
            lie_qwen_vision_rgb_allocate, &rgb, &slot, &width, &height,
            &pixel_bytes, error);
        if (status == LIE_OK) {
            lie_qwen_image_grid grid = {0};
            size_t image_tokens = 0;
            status = lie_qwen_vision_prompt_plan_add_image(&plan, width,
                height, &grid, &image_tokens, error);
            if (status == LIE_OK) {
                uint8_t prefix_identity[32];
                status = lie_qwen_vision_identity_append(identity, grid,
                    rgb.slots[slot], pixel_bytes, prefix_identity, error);
                if (status == LIE_OK)
                    status = lie_qwen_vision_prompt_scope_append_rgb(scope,
                        grid, prefix_identity, &rgb, slot, width, height,
                        error);
                if (status == LIE_OK)
                    status = lie_qwen_vision_prompt_scope_repeat_token(scope,
                        image_token, image_tokens, error);
            }
        }
        lie_qwen_vision_rgb_staging_close(&rgb);
        if (status != LIE_OK) goto done;
        /* Keep the original post-transfer validation before the next image. */
        const uint8_t *owned_pixels = NULL;
        size_t owned_bytes = 0;
        uint32_t owned_width = 0, owned_height = 0;
        status = lie_qwen_vision_prompt_scope_rgb(scope, index,
            &owned_pixels, &owned_bytes, &owned_width, &owned_height, error);
        if (status != LIE_OK) goto done;
    }

    size_t text_offset = 0, text_bytes = 0;
    status = lie_qwen_vision_prompt_plan_finish(&plan, &text_offset,
        &text_bytes, error);
    if (status != LIE_OK) goto done;
    status = append_text(tokens, &plan, scope, rendered + text_offset,
        text_bytes, error);
    if (status != LIE_OK) goto done;

    lie_qwen_vision_prepared prepared = {0};
    prepared.scope = scope;
    status = lie_qwen_vision_prompt_scope_tokens(scope, &prepared.tokens,
        &prepared.token_count, error);
    if (status != LIE_OK) goto done;

    uint32_t *suffix = NULL;
    size_t suffix_count = 0;
    status = tokens->encode_alloc(tokens->context,
        rendered + request->stable_prefix_bytes,
        request->rendered_bytes - request->stable_prefix_bytes,
        &suffix, &suffix_count, error);
    if (status == LIE_OK && suffix_count && !suffix)
        status = invalid(error, "vision tokenizer returned no token IDs");
    if (status == LIE_OK)
        status = lie_qwen_vision_prompt_stable_prefix(prepared.tokens,
            prepared.token_count, suffix, suffix_count,
            &prepared.stable_prefix_tokens, error);
    tokens->release_ids(tokens->context, &suffix);
    if (status != LIE_OK) goto done;

    status = lie_qwen_vision_prompt_scope_grids(scope, &prepared.grids,
        &prepared.grid_count, error);
    if (status != LIE_OK) goto done;
    status = lie_qwen_vision_layout_validate(prepared.grids,
        prepared.grid_count, request->max_context, error);
    if (status != LIE_OK) goto done;
    uint8_t digest[32] = {0};
    if (request->image_count) {
        status = lie_qwen_vision_identity_digest(identity, digest, error);
        if (status != LIE_OK) goto done;
    }
    status = lie_qwen_vision_prompt_scope_complete(scope,
        request->image_count ? digest : NULL, error);
    if (status == LIE_OK) {
        *out = prepared;
        scope = NULL;
    }

done:
    lie_qwen_vision_identity_close(&identity);
    lie_qwen_vision_prompt_scope_close(&scope);
    return status;
}
