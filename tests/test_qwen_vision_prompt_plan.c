/* SPDX-License-Identifier: MIT */
#include "lie/qwen_vision_prompt_plan.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    static const char rendered[] = "A<|image_pad|>B<|image_pad|>C";
    const size_t offsets[] = {1, 15};
    lie_qwen_vision_prompt_plan plan = {0};
    lie_error error = {0};
    size_t start = 99, bytes = 99, count = 99, stable = 99;
    lie_qwen_image_grid grid = {0};
    assert(lie_qwen_vision_prompt_plan_init(&plan, rendered,
        sizeof(rendered) - 1, offsets, 2, 29, 20, &error) == LIE_OK);
    assert(lie_qwen_vision_prompt_plan_before_image(&plan, 0,
        &start, &bytes, &error) == LIE_OK && start == 0 && bytes == 1);
    assert(lie_qwen_vision_prompt_plan_add_text(&plan, 1, &error) == LIE_OK);
    assert(lie_qwen_vision_prompt_plan_add_image(&plan, 64, 32,
        &grid, &count, &error) == LIE_OK);
    assert(grid.offset == 1 && grid.height == 1 && grid.width == 2 && count == 2);
    assert(lie_qwen_vision_prompt_plan_before_image(&plan, 1,
        &start, &bytes, &error) == LIE_OK && start == 14 && bytes == 1);
    assert(lie_qwen_vision_prompt_plan_add_text(&plan, 1, &error) == LIE_OK);
    assert(lie_qwen_vision_prompt_plan_add_image(&plan, 32, 64,
        &grid, &count, &error) == LIE_OK);
    assert(grid.offset == 4 && grid.height == 2 && grid.width == 1 && count == 2);
    assert(lie_qwen_vision_prompt_plan_finish(&plan, &start, &bytes,
        &error) == LIE_OK && start == 28 && bytes == 1);
    assert(lie_qwen_vision_prompt_plan_add_text(&plan, 1, &error) == LIE_OK);
    const uint32_t tokens[] = {1, 248056, 248056, 2, 248056, 248056, 3};
    const uint32_t suffix[] = {3};
    assert(lie_qwen_vision_prompt_stable_prefix(tokens, 7, suffix, 1,
        &stable, &error) == LIE_OK && stable == 6);
    const uint32_t wrong[] = {2};
    assert(lie_qwen_vision_prompt_stable_prefix(tokens, 7, wrong, 1,
        &stable, &error) == LIE_INVALID && stable == 6);
    assert(lie_qwen_vision_prompt_plan_add_text(&plan, 14, &error) == LIE_INVALID);
    assert(plan.token_count == 7);

    const size_t bad_offsets[] = {1, 14};
    assert(lie_qwen_vision_prompt_plan_init(&plan, rendered,
        sizeof(rendered) - 1, bad_offsets, 2, 29, 20, &error) == LIE_OK);
    assert(lie_qwen_vision_prompt_plan_before_image(&plan, 0,
        &start, &bytes, &error) == LIE_OK);
    assert(lie_qwen_vision_prompt_plan_before_image(&plan, 1,
        &start, &bytes, &error) == LIE_INVALID);
    assert(lie_qwen_vision_prompt_plan_finish(&plan, &start, &bytes,
        &error) == LIE_INVALID);
    assert(lie_qwen_vision_prompt_plan_init(&plan, rendered,
        sizeof(rendered) - 1, offsets, 2, 30, 20, &error) == LIE_INVALID);
    puts("Qwen vision prompt placement and stable-prefix boundary pass");
    return 0;
}
