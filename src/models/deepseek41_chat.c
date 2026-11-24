/* SPDX-License-Identifier: MIT */
/* Plain text framing follows Antirez DS4 b3f50180, ds4_server.c
 * render_deepseek41_chat_ordered. This owner treats message bytes literally. */
#include "deepseek41_chat.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char *text;
    lie_prompt_span *content;
    size_t bytes, spans;
    bool overflow;
} chat_sink;

static lie_status fail(lie_error *e, lie_status code, const char *message) {
    if (e)
        snprintf(e->message, sizeof(e->message), "%s", message);
    return code;
}

static void append(chat_sink *s, const char *text, size_t bytes, bool literal) {
    if (!bytes || s->overflow)
        return;
    if (bytes > LIE_DEEPSEEK41_CHAT_PROMPT_MAX_BYTES - s->bytes) {
        s->overflow = true;
        return;
    }
    if (s->text)
        memcpy(s->text + s->bytes, text, bytes);
    if (literal) {
        if (s->content)
            s->content[s->spans] = (lie_prompt_span){s->bytes, bytes};
        ++s->spans;
    }
    s->bytes += bytes;
}

static void marker(chat_sink *s, const char *text) {
    append(s, text, strlen(text), false);
}

static void render(chat_sink *s, const lie_chat_template *request, size_t last_user) {
    const bool think = request->reasoning.mode == LIE_THINKING_ON;
    const bool effort = think && (request->reasoning.effort == LIE_REASONING_DEFAULT ||
        request->reasoning.effort == LIE_REASONING_HIGH || request->reasoning.effort == LIE_REASONING_XHIGH);
    marker(s, "<｜begin▁of▁sentence｜>");
    if (effort)
        marker(s, "<｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n");

    bool pending = false;
    bool user_open = false;
    for (size_t i = 0; i < request->count; ++i) {
        const lie_chat_message *m = request->messages + i;
        if (m->role == LIE_CHAT_SYSTEM) {
            if (i || !effort)
                marker(s, "<｜System｜>");
            append(s, m->content, m->bytes, true);
            pending = i > 0u;
            user_open = false;
        } else if (m->role == LIE_CHAT_USER) {
            marker(s, user_open ? "\n\n" : "<｜User｜>");
            append(s, m->content, m->bytes, true);
            pending = user_open = true;
        } else {
            if (pending) {
                marker(s, "<｜Assistant｜>");
                if (think && i > last_user && !request->reasoning.discard_history) {
                    marker(s, "<think>");
                    const char *thought = request->details ? request->details[i].reasoning_content : NULL;
                    if (thought)
                        append(s, thought, strnlen(thought, LIE_DEEPSEEK41_CHAT_PROMPT_MAX_BYTES + 1u), true);
                }
                marker(s, "</think>");
            }
            append(s, m->content, m->bytes, true);
            marker(s, "<｜end▁of▁sentence｜>");
            pending = user_open = false;
        }
    }
    if (pending) {
        marker(s, "<｜Assistant｜>");
        marker(s, think ? "<think>" : "</think>");
    }
}

lie_status lie_deepseek41_chat_tokens(const lie_deepseek41_tokenizer *tokenizer,
    const lie_chat_template *request, int32_t *out, size_t capacity, size_t *required, lie_error *e) {
    if (!tokenizer || !request || !request->messages || !request->count ||
        request->count > LIE_CHAT_MAX_MESSAGES || !required || (!out && capacity) ||
        (unsigned)request->reasoning.mode > LIE_THINKING_ON ||
        (unsigned)request->reasoning.effort > LIE_REASONING_XHIGH)
        return fail(e, LIE_INVALID, "Invalid DeepSeek V4.1 chat request");
    if (request->tool_count || request->require_tool_call)
        return fail(e, LIE_UNSUPPORTED, "DeepSeek V4.1 DSML tools are unavailable");

    size_t last_user = 0;
    for (size_t i = 0; i < request->count; ++i) {
        const lie_chat_message *m = request->messages + i;
        const lie_chat_details *d = request->details ? request->details + i : NULL;
        if ((unsigned)m->role > LIE_CHAT_TOOL || (!m->content && m->bytes))
            return fail(e, LIE_INVALID, "Invalid DeepSeek V4.1 chat message");
        if (m->role == LIE_CHAT_TOOL || (d && d->call_count))
            return fail(e, LIE_UNSUPPORTED, "DeepSeek V4.1 DSML tool history is unavailable");
        if (m->role == LIE_CHAT_USER || (i && m->role == LIE_CHAT_SYSTEM))
            last_user = i;
    }
    chat_sink plan = {0};
    render(&plan, request, last_user);
    if (plan.overflow)
        return fail(e, LIE_RESOURCE_LIMIT, "DeepSeek V4.1 chat exceeds its render budget");

    chat_sink output = {.text = malloc(plan.bytes),
                        .content = plan.spans ? malloc(plan.spans * sizeof(lie_prompt_span)) : NULL};
    if (!output.text || (plan.spans && !output.content)) {
        free(output.text);
        free(output.content);
        return fail(e, LIE_RESOURCE_LIMIT, "Cannot allocate DeepSeek V4.1 chat render buffer");
    }
    render(&output, request, last_user);
    lie_status status = lie_deepseek41_tokenize_prompt(tokenizer, output.text, output.bytes,
        output.content, output.spans, 0, output.bytes, out, capacity, required, e);
    free(output.content);
    free(output.text);
    return status;
}
