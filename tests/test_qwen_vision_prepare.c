/* SPDX-License-Identifier: MIT */
#include "lie/qwen_vision_prepare.h"
#include <assert.h>
#include <stdlib.h>

typedef struct { unsigned calls, releases; int fail_suffix; } fake_tokens;

static lie_status encode(void *context, const char *text, size_t bytes,
                         uint32_t **out, size_t *count, lie_error *error) {
    fake_tokens *fake = context;
    ++fake->calls;
    assert(text && bytes == 2);
    *out = malloc(sizeof(**out));
    if (!*out) return LIE_RESOURCE_LIMIT;
    (*out)[0] = 42;
    *count = 1;
    if (fake->fail_suffix && fake->calls == 2) {
        if (error) {
            error->message[0] = 'x';
            error->message[1] = 0;
        }
        return LIE_BACKEND_FAILED;
    }
    return LIE_OK;
}
static void release(void *context, uint32_t **ids) {
    fake_tokens *fake = context;
    ++fake->releases;
    free(*ids);
    *ids = NULL;
}

int main(void) {
    lie_error error = {0};
    fake_tokens fake = {.fail_suffix = 1};
    lie_qwen_vision_token_callbacks callbacks = {&fake, encode, release};
    const lie_qwen_vision_prepare_request request = {
        .rendered = "ab", .rendered_bytes = 2, .stable_prefix_bytes = 0,
        .max_context = 16};
    lie_qwen_vision_prepared out = {.token_count = 99};
    assert(lie_qwen_vision_prepare_rendered(&request, &callbacks, &out,
        &error) == LIE_BACKEND_FAILED);
    assert(!out.scope && out.token_count == 99 && fake.calls == 2 &&
           fake.releases == 2);
    fake = (fake_tokens){0};
    assert(lie_qwen_vision_prepare_rendered(&request, &callbacks, &out,
        &error) == LIE_OK);
    assert(out.scope && out.token_count == 1 && out.tokens[0] == 42 &&
           out.stable_prefix_tokens == 0 && !out.grid_count &&
           fake.calls == 2 && fake.releases == 2);
    lie_qwen_vision_prompt_scope_close(&out.scope);
    assert(!out.scope);
    return 0;
}
