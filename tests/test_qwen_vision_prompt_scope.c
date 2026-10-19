/* SPDX-License-Identifier: MIT */
#include "lie/qwen_vision_prompt_scope.h"
#include <assert.h>
#include <string.h>

int main(void) {
    lie_error error = {0};
    lie_qwen_vision_prompt_scope *scope = NULL;
    const uint8_t *view = NULL;
    size_t bytes = 99;
    const uint8_t first[32] = {1}, second[32] = {2}, full[32] = {3};
    assert(lie_qwen_vision_prompt_scope_open(&scope, &error) == LIE_OK);
    const uint32_t beginning[] = {1, 2, 3};
    const uint32_t ending[] = {9, 10};
    const uint32_t *tokens = NULL;
    size_t token_count = 0;
    const lie_qwen_image_grid *grids = NULL;
    size_t grid_count = 0;
    assert(lie_qwen_vision_prompt_scope_add_tokens(scope, beginning, 3,
        &error) == LIE_OK);
    assert(lie_qwen_vision_prompt_scope_repeat_token(scope, 248056, 4,
        &error) == LIE_OK);
    assert(lie_qwen_vision_prompt_scope_add_tokens(scope, ending, 2,
        &error) == LIE_OK);
    assert(lie_qwen_vision_prompt_scope_tokens(scope, &tokens, &token_count,
        &error) == LIE_OK && token_count == 9);
    assert(!memcmp(tokens, beginning, sizeof(beginning)) &&
        tokens[3] == 248056 && tokens[6] == 248056 && tokens[7] == 9 &&
        tokens[8] == 10);
    assert(lie_qwen_vision_prompt_scope_add_tokens(scope, NULL, 1,
        &error) == LIE_INVALID);
    assert(lie_qwen_vision_prompt_scope_repeat_token(scope, 1, SIZE_MAX,
        &error) == LIE_RESOURCE_LIMIT);
    assert(lie_qwen_vision_prompt_scope_tokens(scope, &tokens, &token_count,
        &error) == LIE_OK && token_count == 9);
    assert(lie_qwen_vision_prompt_scope_append(scope,
        (lie_qwen_image_grid){5, 1, 2}, first, &error) == LIE_OK);
    assert(lie_qwen_vision_prompt_scope_append(scope,
        (lie_qwen_image_grid){20, 2, 2}, second, &error) == LIE_OK);
    assert(lie_qwen_vision_prompt_scope_grids(scope, &grids, &grid_count,
        &error) == LIE_OK && grid_count == 2 &&
        grids[0].offset == 5 && grids[0].height == 1 &&
        grids[1].offset == 20 && grids[1].width == 2);
    assert(lie_qwen_vision_prompt_scope_prefix(scope, 21, &view, &bytes,
        &error) == LIE_INVALID);
    assert(lie_qwen_vision_prompt_scope_complete(scope, full, &error) == LIE_OK);
    assert(lie_qwen_vision_prompt_scope_repeat_token(scope, 1, 1,
        &error) == LIE_INVALID);
    assert(lie_qwen_vision_prompt_scope_prefix(scope, 5, &view, &bytes,
        &error) == LIE_OK && !view && !bytes);
    assert(lie_qwen_vision_prompt_scope_prefix(scope, 6, &view, &bytes,
        &error) == LIE_OK && bytes == 32 && !memcmp(view, first, 32));
    assert(lie_qwen_vision_prompt_scope_prefix(scope, 20, &view, &bytes,
        &error) == LIE_OK && bytes == 32 && !memcmp(view, first, 32));
    assert(lie_qwen_vision_prompt_scope_prefix(scope, 21, &view, &bytes,
        &error) == LIE_OK && bytes == 32 && !memcmp(view, second, 32));
    assert(lie_qwen_vision_prompt_scope_full(scope, &view, &bytes,
        &error) == LIE_OK && bytes == 32 && !memcmp(view, full, 32));
    assert(lie_qwen_vision_prompt_scope_append(scope,
        (lie_qwen_image_grid){30, 1, 1}, second, &error) == LIE_INVALID);
    assert(lie_qwen_vision_prompt_scope_complete(scope, full, &error) == LIE_INVALID);
    lie_qwen_vision_prompt_scope_close(&scope);
    assert(lie_qwen_vision_prompt_scope_open(&scope, &error) == LIE_OK);
    assert(lie_qwen_vision_prompt_scope_grids(scope, &grids, &grid_count,
        &error) == LIE_OK && !grids && !grid_count);
    assert(lie_qwen_vision_prompt_scope_add_tokens(scope, beginning, 3,
        &error) == LIE_OK);
    assert(lie_qwen_vision_prompt_scope_complete(scope, NULL, &error) == LIE_OK);
    assert(lie_qwen_vision_prompt_scope_full(scope, &view, &bytes,
        &error) == LIE_OK && !view && !bytes);
    assert(lie_qwen_vision_prompt_scope_tokens(scope, &tokens, &token_count,
        &error) == LIE_OK && token_count == 3 &&
        !memcmp(tokens, beginning, sizeof(beginning)));
    lie_qwen_vision_prompt_scope_close(&scope);
    assert(!scope);
    lie_qwen_vision_prompt_scope_close(&scope);
    lie_qwen_vision_rgb_staging staging = {0};
    uint8_t *decoded = lie_qwen_vision_rgb_allocate(&staging, 0, 6);
    uint8_t *resized = lie_qwen_vision_rgb_allocate(&staging, 1, 6);
    assert(decoded && resized && !lie_qwen_vision_rgb_allocate(&staging, 2, 6));
    memcpy(resized, "abcdef", 6);
    assert(lie_qwen_vision_prompt_scope_open(&scope, &error) == LIE_OK);
    assert(lie_qwen_vision_prompt_scope_append_rgb(scope,
        (lie_qwen_image_grid){5, 1, 2}, first, &staging, 1, 1, 1,
        &error) == LIE_INVALID);
    assert(lie_qwen_vision_prompt_scope_append_rgb(scope,
        (lie_qwen_image_grid){5, 1, 2}, first, &staging, 1,
        UINT32_MAX, UINT32_MAX, &error) == LIE_INVALID);
    assert(staging.slots[1] == resized);
    assert(lie_qwen_vision_prompt_scope_append_rgb(scope,
        (lie_qwen_image_grid){5, 1, 2}, first, &staging, 1, 2, 1,
        &error) == LIE_OK);
    assert(!staging.slots[1]);
    lie_qwen_vision_rgb_staging_close(&staging);
    assert(!staging.slots[0]);
    const uint8_t *rgb = NULL;
    uint32_t width = 0, height = 0;
    assert(lie_qwen_vision_prompt_scope_rgb(scope, 0, &rgb, &bytes,
        &width, &height, &error) == LIE_OK);
    assert(rgb == resized && bytes == 6 && width == 2 && height == 1 &&
        !memcmp(rgb, "abcdef", 6));
    lie_qwen_vision_prompt_scope_close(&scope);
    return 0;
}
