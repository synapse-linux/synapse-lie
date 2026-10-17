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
    assert(lie_qwen_vision_prompt_scope_append(scope,
        (lie_qwen_image_grid){5, 1, 2}, first, &error) == LIE_OK);
    assert(lie_qwen_vision_prompt_scope_append(scope,
        (lie_qwen_image_grid){20, 2, 2}, second, &error) == LIE_OK);
    assert(lie_qwen_vision_prompt_scope_prefix(scope, 21, &view, &bytes,
        &error) == LIE_INVALID);
    assert(lie_qwen_vision_prompt_scope_complete(scope, full, &error) == LIE_OK);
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
    assert(!scope);
    lie_qwen_vision_prompt_scope_close(&scope);
    return 0;
}
