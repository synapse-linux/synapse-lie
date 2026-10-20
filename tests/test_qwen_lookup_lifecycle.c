/* SPDX-License-Identifier: MIT */
/* Production C17 lifecycle with recording device leaves. No model arithmetic. */
#include "lie/qwen_session_control.h"
#include "lie/qwen_snapshot_host.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>

typedef struct { unsigned resets, forwards; bool refuse, refuse_reset; } device;
static lie_status reset(void *raw, lie_error *e) {
    (void)e; device *d = raw; ++d->resets;
    return d->refuse_reset ? LIE_BACKEND_FAILED : LIE_OK;
}
static lie_status noop(void *raw, lie_error *e) {
    (void)raw; (void)e; return LIE_OK;
}
static lie_status catch_up(void *raw, int32_t token, lie_error *e) {
    (void)token; return noop(raw, e);
}
static lie_status forward(void *raw, const int32_t *tokens, size_t count,
    bool prefill, float *logits, lie_error *e) {
    (void)tokens; (void)count; (void)prefill; (void)logits; (void)e;
    device *d = raw; ++d->forwards;
    return d->refuse ? LIE_BACKEND_FAILED : LIE_OK;
}
static const lie_qwen_session_control_operations ops = {
    reset, noop, noop, catch_up, forward
};
static lie_qwen_prompt_lookup_state state(lie_qwen_session_host *h) {
    lie_qwen_prompt_lookup_state s;
    assert(lie_qwen_prompt_lookup_save(h->prompt_lookup, &s, NULL) == LIE_OK);
    return s;
}
static void open_host(lie_qwen_session_host *h) {
    lie_qwen_session_host_init(h);
    assert(lie_session_buffer_resize(&h->logits, 3) == LIE_OK);
    assert(lie_qwen_prompt_lookup_open(128, SIZE_MAX, &h->prompt_lookup, NULL) == LIE_OK);
}
static void arm_request(lie_qwen_session_host *h, uint32_t boundary) {
    bool eligible;
    assert(lie_qwen_prompt_lookup_step(h->prompt_lookup, boundary, &eligible, NULL) == LIE_OK && !eligible);
    assert(lie_qwen_prompt_lookup_step(h->prompt_lookup, boundary, &eligible, NULL) == LIE_OK && eligible);
    assert(lie_qwen_prompt_lookup_extend(h->prompt_lookup, h->tokens.data,
        h->tokens.count, true, NULL) == LIE_OK);
    assert(lie_qwen_prompt_lookup_observe(h->prompt_lookup, 20, 7, 5, NULL) == LIE_OK);
    assert(state(h).resume == 25 && state(h).request_start == boundary);
}
static void requests(void) {
    lie_qwen_session_host h; open_host(&h);
    int32_t prompt[96]; for (unsigned i = 0; i < 96; ++i) prompt[i] = (int32_t)(i % 32);
    device d = {0}; lie_qwen_session_execution ex = {&ops, &d, 128, 32, 8, true, NULL, false};
    const size_t fixed_bytes = lie_qwen_prompt_lookup_owned_bytes(h.prompt_lookup);
    assert(lie_qwen_session_host_owned_bytes(&h) == fixed_bytes + h.logits.capacity * sizeof(float));
    assert(lie_qwen_session_sync(&h, &ex, prompt, 64, NULL) == LIE_OK);
    arm_request(&h, 64);
    unsigned forwards = d.forwards;
    /* A resident exact-prefix request must not inherit the previous cursor. */
    assert(lie_qwen_session_sync(&h, &ex, prompt, 64, NULL) == LIE_OK);
    assert(d.forwards == forwards && lie_qwen_prompt_lookup_indexed(h.prompt_lookup) == 64);
    assert(state(&h).request_start == UINT32_MAX && state(&h).resume == UINT32_MAX);
    arm_request(&h, 64);
    assert(lie_qwen_session_evaluate(&h, &ex, 0, NULL) == LIE_OK);
    assert(state(&h).request_start == 64 && state(&h).resume == 25);
    /* Invalid new input must not create a new request or discard valid state. */
    assert(lie_qwen_session_sync(&h, &ex, prompt, 0, NULL) == LIE_INVALID);
    assert(lie_qwen_session_sync(&h, &ex, prompt, 129, NULL) == LIE_INVALID);
    assert(state(&h).request_start == 64 && state(&h).resume == 25);
    /* Failed forward leaves invalid host state; explicit recovery clears it. */
    d.refuse = true;
    assert(lie_qwen_session_sync(&h, &ex, prompt, 96, NULL) == LIE_BACKEND_FAILED && !h.valid);
    d.refuse = false;
    assert(lie_qwen_session_sync(&h, &ex, prompt, 96, NULL) == LIE_OK && h.valid);
    assert(d.resets == 1 && lie_qwen_prompt_lookup_indexed(h.prompt_lookup) == 0);
    assert(state(&h).request_start == UINT32_MAX && state(&h).resume == UINT32_MAX);
    arm_request(&h, 96);
    prompt[0] = 199;
    assert(lie_qwen_session_sync(&h, &ex, prompt, 32, NULL) == LIE_OK && d.resets == 2);
    assert(lie_qwen_prompt_lookup_indexed(h.prompt_lookup) == 0);
    arm_request(&h, 32);
    d.refuse_reset = true;
    assert(lie_qwen_session_reset(&h, &ops, &d, NULL) == LIE_BACKEND_FAILED && !h.valid);
    assert(lie_qwen_prompt_lookup_indexed(h.prompt_lookup) == 32 && state(&h).resume == 25);
    d.refuse_reset = false;
    assert(lie_qwen_session_reset(&h, &ops, &d, NULL) == LIE_OK && h.valid);
    assert(lie_qwen_prompt_lookup_indexed(h.prompt_lookup) == 0 && state(&h).resume == UINT32_MAX);
    lie_qwen_session_host_release(&h);
    assert(!h.prompt_lookup && lie_qwen_session_host_owned_bytes(&h) == 0 && !h.valid);
    lie_qwen_session_host_release(&h);
}
static void snapshots(void) {
    lie_qwen_session_host h; open_host(&h);
    int32_t tokens[96]; for (unsigned i = 0; i < 96; ++i) tokens[i] = (int32_t)(i % 32);
    assert(lie_session_buffer_assign(&h.tokens, tokens, 96) == LIE_OK);
    arm_request(&h, 64);
    const lie_qwen_prompt_lookup_state saved = state(&h);
    const int32_t tail[3] = {0, 1, 2};
    lie_qwen_prompt_lookup_match before, after;
    assert(lie_qwen_prompt_lookup_find(h.prompt_lookup, tokens, 96, tail, 3,
        12, &before, NULL) == LIE_OK && before.length);
    lie_qwen_snapshot_header header = {.magic={'Q','F','N','S','E','S','S','1'},
        .version=LIE_QWEN_SNAPSHOT_LOOKUP_VERSION, .vocab_size=3,
        .token_count=96, .hidden_rows=3, .executor_bytes=5, .policy_concurrency=1};
    size_t bytes, legacy, offset = 777;
    assert(lie_qwen_snapshot_lookup_size(96, 3, 0, &bytes, NULL) == LIE_OK);
    assert(lie_qwen_snapshot_host_size(96, 3, 0, &legacy, NULL) == LIE_OK && bytes == legacy + 8);
    uint8_t *payload = malloc(bytes + 5); assert(payload); memset(payload, 0xa5, bytes + 5);
    assert(lie_qwen_snapshot_host_pack(payload, bytes + 5, &header, NULL,
        tokens, h.logits.data, &offset, NULL) == LIE_INVALID && offset == 777);
    lie_qwen_prompt_lookup_state invalid = {97, 64};
    assert(lie_qwen_snapshot_lookup_pack(payload, bytes + 5, &header, &invalid,
        NULL, tokens, h.logits.data, &offset, NULL) == LIE_INVALID && payload[0] == 0xa5);
    assert(lie_qwen_snapshot_lookup_pack(payload, bytes + 5, &header, &saved,
        NULL, tokens, h.logits.data, &offset, NULL) == LIE_OK && offset == bytes);
    lie_qwen_snapshot_host_view view;
    for (size_t n = 0; n < bytes + 5; ++n) {
        memset(&view, 0x59, sizeof(view));
        lie_qwen_snapshot_host_view unchanged; memcpy(&unchanged, &view, sizeof(view));
        assert(lie_qwen_snapshot_lookup_parse(payload, n, 3, 128, 1, &view, NULL) == LIE_INVALID);
        assert(memcmp(&view, &unchanged, sizeof(view)) == 0);
    }
    assert(lie_qwen_snapshot_host_parse(payload, bytes + 5, 3, 128, 1, &view, NULL) == LIE_INVALID);
    assert(lie_qwen_snapshot_lookup_parse(payload, bytes + 5, 3, 128, 1, &view, NULL) == LIE_OK);
    assert(view.lookup.resume == 25 && view.lookup.request_start == 64 && view.executor == payload + bytes);
    memcpy(payload + sizeof(header), &invalid, sizeof(invalid));
    assert(lie_qwen_snapshot_lookup_parse(payload, bytes + 5, 3, 128, 1, &view, NULL) == LIE_INVALID);
    memcpy(payload + sizeof(header), &saved, sizeof(saved));
    lie_session_buffer staged_tokens = {.type=LIE_SESSION_STORAGE_I32};
    lie_session_buffer staged_logits = {.type=LIE_SESSION_STORAGE_F32};
    assert(lie_session_buffer_assign(&staged_tokens, view.tokens, 96) == LIE_OK);
    assert(lie_session_buffer_assign(&staged_logits, view.logits, 3) == LIE_OK);
    lie_qwen_mtp_length policy, restored;
    lie_qwen_mtp_length_init(&policy, 7, 1); restored = policy;
    h.valid = false; void *original_tokens = h.tokens.data;
    assert(lie_qwen_snapshot_restore_commit(&h, &policy, &restored,
        &staged_tokens, &staged_logits, 96, 3, NULL) == LIE_INVALID);
    assert(lie_qwen_snapshot_restore_lookup_commit(&h, &policy, &restored,
        &staged_tokens, &staged_logits, 96, 3, &invalid, NULL) == LIE_INVALID);
    assert(h.tokens.data == original_tokens && staged_tokens.count == 96 && !h.valid);
    assert(lie_qwen_snapshot_restore_lookup_commit(&h, &policy, &restored,
        &staged_tokens, &staged_logits, 96, 3, &saved, NULL) == LIE_OK && h.valid);
    assert(!staged_tokens.data && !staged_logits.data && h.hidden_base == 93);
    assert(lie_qwen_prompt_lookup_indexed(h.prompt_lookup) == 0);
    assert(state(&h).resume == 25 && state(&h).request_start == 64);
    assert(lie_qwen_prompt_lookup_extend(h.prompt_lookup, h.tokens.data,
        h.tokens.count, true, NULL) == LIE_OK);
    assert(lie_qwen_prompt_lookup_indexed(h.prompt_lookup) == 64);
    assert(lie_qwen_prompt_lookup_find(h.prompt_lookup, h.tokens.data, 96,
        tail, 3, 12, &after, NULL) == LIE_OK);
    assert(before.start == after.start && before.length == after.length);
    free(payload); lie_qwen_session_host_release(&h);
}
int main(void) { requests(); snapshots(); return 0; }
