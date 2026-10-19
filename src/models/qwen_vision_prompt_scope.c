/* SPDX-License-Identifier: MIT */
#include "lie/qwen_vision_prompt_scope.h"
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint8_t identity[32];
    uint8_t *pixels;
    size_t pixel_bytes;
    uint32_t width, height;
} image_scope;
struct lie_qwen_vision_prompt_scope {
    uint32_t *tokens;
    size_t token_count, token_capacity;
    image_scope *images;
    lie_qwen_image_grid *grids;
    size_t count, capacity;
    uint8_t full[32];
    bool complete;
};
static lie_status fail(lie_error *error, lie_status status, const char *message) {
    if (error) snprintf(error->message, sizeof(error->message), "%s", message);
    return status;
}
uint8_t *lie_qwen_vision_rgb_allocate(void *context, unsigned slot, size_t bytes) {
    lie_qwen_vision_rgb_staging *staging = context;
    if (!staging || slot > 1 || !bytes) return NULL;
    uint8_t *grown = realloc(staging->slots[slot], bytes);
    if (!grown) return NULL;
    staging->slots[slot] = grown;
    staging->bytes[slot] = bytes;
    return grown;
}
void lie_qwen_vision_rgb_staging_close(lie_qwen_vision_rgb_staging *staging) {
    if (!staging) return;
    for (unsigned slot = 0; slot < 2; ++slot) {
        free(staging->slots[slot]);
        staging->slots[slot] = NULL;
        staging->bytes[slot] = 0;
    }
}
lie_status lie_qwen_vision_prompt_scope_open(lie_qwen_vision_prompt_scope **out,
                                             lie_error *error) {
    if (!out || *out) return fail(error, LIE_INVALID, "invalid Qwen vision scope output");
    *out = calloc(1, sizeof(**out));
    return *out ? LIE_OK : fail(error, LIE_RESOURCE_LIMIT, "Qwen vision scope allocation failed");
}
static lie_status reserve_tokens(lie_qwen_vision_prompt_scope *scope,
                                 size_t count, lie_error *error) {
    const size_t max_tokens = SIZE_MAX / sizeof(uint32_t);
    if (count > max_tokens - scope->token_count)
        return fail(error, LIE_RESOURCE_LIMIT, "Qwen vision token capacity overflow");
    const size_t needed = scope->token_count + count;
    if (needed <= scope->token_capacity) return LIE_OK;
    size_t next = scope->token_capacity ? scope->token_capacity : 64;
    while (next < needed) {
        if (next > max_tokens / 2) { next = needed; break; }
        next *= 2;
    }
    uint32_t *grown = realloc(scope->tokens, next * sizeof(*grown));
    if (!grown)
        return fail(error, LIE_RESOURCE_LIMIT, "Qwen vision token allocation failed");
    scope->tokens = grown;
    scope->token_capacity = next;
    return LIE_OK;
}
lie_status lie_qwen_vision_prompt_scope_add_tokens(lie_qwen_vision_prompt_scope *scope,
    const uint32_t *tokens, size_t count, lie_error *error) {
    if (!scope || scope->complete || (count && !tokens))
        return fail(error, LIE_INVALID, "invalid Qwen vision token append");
    lie_status status = reserve_tokens(scope, count, error);
    if (status != LIE_OK) return status;
    if (count) memcpy(scope->tokens + scope->token_count, tokens, count * sizeof(*tokens));
    scope->token_count += count;
    return LIE_OK;
}
lie_status lie_qwen_vision_prompt_scope_repeat_token(lie_qwen_vision_prompt_scope *scope,
    uint32_t token, size_t count, lie_error *error) {
    if (!scope || scope->complete)
        return fail(error, LIE_INVALID, "invalid Qwen vision token repeat");
    lie_status status = reserve_tokens(scope, count, error);
    if (status != LIE_OK) return status;
    for (size_t i = 0; i < count; ++i) scope->tokens[scope->token_count + i] = token;
    scope->token_count += count;
    return LIE_OK;
}
lie_status lie_qwen_vision_prompt_scope_tokens(const lie_qwen_vision_prompt_scope *scope,
    const uint32_t **tokens, size_t *count, lie_error *error) {
    if (!scope || !tokens || !count)
        return fail(error, LIE_INVALID, "invalid Qwen vision token view");
    *tokens = scope->tokens;
    *count = scope->token_count;
    return LIE_OK;
}
lie_status lie_qwen_vision_prompt_scope_grids(const lie_qwen_vision_prompt_scope *scope,
    const lie_qwen_image_grid **grids, size_t *count, lie_error *error) {
    if (!scope || !grids || !count)
        return fail(error, LIE_INVALID, "invalid Qwen vision grid view");
    *grids = scope->grids;
    *count = scope->count;
    return LIE_OK;
}
lie_status lie_qwen_vision_prompt_scope_append(lie_qwen_vision_prompt_scope *scope,
    lie_qwen_image_grid grid, const uint8_t prefix_identity[32], lie_error *error) {
    if (!scope || !prefix_identity || scope->complete ||
        scope->count >= LIE_QWEN_VISION_MAX_GRIDS)
        return fail(error, LIE_INVALID, "invalid Qwen vision image scope");
    if (scope->count == scope->capacity) {
        size_t next = scope->capacity ? scope->capacity * 2 : 4;
        if (next > LIE_QWEN_VISION_MAX_GRIDS) next = LIE_QWEN_VISION_MAX_GRIDS;
        image_scope *grown = realloc(scope->images, next * sizeof(*grown));
        if (!grown) return fail(error, LIE_RESOURCE_LIMIT, "Qwen vision scope allocation failed");
        scope->images = grown;
        lie_qwen_image_grid *grown_grids = realloc(scope->grids,
            next * sizeof(*grown_grids));
        if (!grown_grids)
            return fail(error, LIE_RESOURCE_LIMIT, "Qwen vision grid allocation failed");
        scope->grids = grown_grids;
        scope->capacity = next;
    }
    scope->grids[scope->count] = grid;
    memcpy(scope->images[scope->count].identity, prefix_identity, 32);
    scope->images[scope->count].pixels = NULL;
    scope->images[scope->count].pixel_bytes = 0;
    scope->images[scope->count].width = 0;
    scope->images[scope->count].height = 0;
    ++scope->count;
    return LIE_OK;
}
lie_status lie_qwen_vision_prompt_scope_append_rgb(lie_qwen_vision_prompt_scope *scope,
    lie_qwen_image_grid grid, const uint8_t prefix_identity[32],
    lie_qwen_vision_rgb_staging *staging, unsigned slot, uint32_t width,
    uint32_t height, lie_error *error) {
    const uint64_t area = (uint64_t)width * height;
    if (!staging || slot > 1 || !width || !height || area > SIZE_MAX / 3 ||
        area * 3 != staging->bytes[slot] ||
        !staging->slots[slot])
        return fail(error, LIE_INVALID, "invalid Qwen vision RGB scope");
    lie_status status = lie_qwen_vision_prompt_scope_append(scope, grid,
        prefix_identity, error);
    if (status != LIE_OK) return status;
    image_scope *image = &scope->images[scope->count - 1];
    image->pixels = staging->slots[slot];
    image->pixel_bytes = staging->bytes[slot];
    image->width = width;
    image->height = height;
    staging->slots[slot] = NULL;
    staging->bytes[slot] = 0;
    return LIE_OK;
}
lie_status lie_qwen_vision_prompt_scope_rgb(const lie_qwen_vision_prompt_scope *scope,
    size_t index, const uint8_t **pixels, size_t *bytes,
    uint32_t *width, uint32_t *height, lie_error *error) {
    if (!scope || index >= scope->count || !pixels || !bytes || !width || !height ||
        !scope->images[index].pixels)
        return fail(error, LIE_INVALID, "invalid Qwen vision RGB view");
    const image_scope *image = &scope->images[index];
    *pixels = image->pixels;
    *bytes = image->pixel_bytes;
    *width = image->width;
    *height = image->height;
    return LIE_OK;
}
lie_status lie_qwen_vision_prompt_scope_complete(lie_qwen_vision_prompt_scope *scope,
    const uint8_t full_identity[32], lie_error *error) {
    if (!scope || (scope->count && !full_identity) ||
        (!scope->count && full_identity) || scope->complete)
        return fail(error, LIE_INVALID, "invalid Qwen vision full scope");
    if (full_identity) memcpy(scope->full, full_identity, 32);
    scope->complete = true;
    return LIE_OK;
}
lie_status lie_qwen_vision_prompt_scope_prefix(
    const lie_qwen_vision_prompt_scope *scope, size_t token_count,
    const uint8_t **identity, size_t *bytes, lie_error *error) {
    if (!scope || !identity || !bytes || !scope->complete)
        return fail(error, LIE_INVALID, "invalid Qwen vision prefix request");
    const uint8_t *selected = NULL;
    for (size_t i = scope->count; i > 0; --i)
        if (scope->grids[i - 1].offset < token_count) {
            selected = scope->images[i - 1].identity;
            break;
        }
    *identity = selected;
    *bytes = selected ? 32 : 0;
    return LIE_OK;
}
lie_status lie_qwen_vision_prompt_scope_full(
    const lie_qwen_vision_prompt_scope *scope, const uint8_t **identity,
    size_t *bytes, lie_error *error) {
    if (!scope || !identity || !bytes || !scope->complete)
        return fail(error, LIE_INVALID, "invalid Qwen vision full scope request");
    *identity = scope->count ? scope->full : NULL;
    *bytes = scope->count ? 32 : 0;
    return LIE_OK;
}
void lie_qwen_vision_prompt_scope_close(lie_qwen_vision_prompt_scope **scope) {
    if (!scope || !*scope) return;
    for (size_t i = 0; i < (*scope)->count; ++i)
        free((*scope)->images[i].pixels);
    free((*scope)->tokens);
    free((*scope)->images);
    free((*scope)->grids);
    free(*scope);
    *scope = NULL;
}
