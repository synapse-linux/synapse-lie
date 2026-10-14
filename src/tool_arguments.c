/* SPDX-License-Identifier: MIT */
#include "lie/tool_arguments.h"
#include "lie/json_parse.h"
#include "lie/text.h"
#include <stdlib.h>
#include <string.h>

bool lie_tool_argument_view_init(const lie_tool_argument *a, lie_tool_argument_view *out) {
    if (!a || !out || !a->name || !a->value || a->is_string > 1 ||
        a->name_bytes > LIE_CHAT_BODY_BYTES || a->value_bytes > LIE_CHAT_BODY_BYTES)
        return false;
    size_t n = a->name_bytes ? a->name_bytes : strnlen(a->name, LIE_CHAT_BODY_BYTES + 1u);
    size_t v = a->value_bytes ? a->value_bytes : strnlen(a->value, LIE_CHAT_BODY_BYTES + 1u);
    if (n > LIE_CHAT_BODY_BYTES || v > LIE_CHAT_BODY_BYTES - n ||
        !lie_utf8_valid(a->name, n, true) || !lie_utf8_valid(a->value, v, a->is_string != 0))
        return false;
    *out = (lie_tool_argument_view){a->name, a->value, n, v, a->is_string != 0};
    return true;
}
static bool count_event(void *context, const lie_json_event *event) {
    (void)event;
    size_t *events = context;
    return ++*events <= 32768u;
}
bool lie_tool_arguments_valid(const lie_tool_call *call) {
    if (!call || call->argument_count > LIE_CHAT_MAX_ARGUMENTS ||
        (call->argument_count && !call->arguments)) return false;
    lie_tool_argument_view views[LIE_CHAT_MAX_ARGUMENTS];
    size_t total = 0, events = 0;
    lie_json_parse_description d; lie_json_parse_description_init(&d);
    d.max_depth = 32; d.max_input_bytes = LIE_CHAT_BODY_BYTES;
    d.max_owned_bytes = 2u * LIE_CHAT_BODY_BYTES; d.max_work = 16u * LIE_CHAT_BODY_BYTES;
    const lie_json_sink sink = {&events, count_event};
    for (size_t i = 0; i < call->argument_count; ++i) {
        lie_tool_argument_view *v = views + i;
        if (!lie_tool_argument_view_init(call->arguments + i, v) ||
            v->name_bytes > LIE_CHAT_BODY_BYTES - total) return false;
        total += v->name_bytes;
        if (v->value_bytes > LIE_CHAT_BODY_BYTES - total) return false;
        total += v->value_bytes;
        for (size_t k = 0; k < i; ++k)
            if (views[k].name_bytes == v->name_bytes &&
                (!v->name_bytes || !memcmp(views[k].name, v->name, v->name_bytes))) return false;
        if (!v->is_string &&
            lie_json_parse_events(v->value, v->value_bytes, &d, &sink, NULL, NULL) != LIE_JSON_PARSE_OK)
            return false;
    }
    return true;
}
typedef struct { char *out; size_t n; bool valid; } writer;
static void put(writer *w, const char *text, size_t n) {
    if (!w->valid) return;
    if (n > LIE_CHAT_BODY_BYTES - w->n) { w->valid = false; return; }
    if (w->out && n) memcpy(w->out + w->n, text, n);
    w->n += n;
}
static void quote(writer *w, const char *p, size_t n) {
    static const char hex[] = "0123456789abcdef";
    put(w, "\"", 1);
    for (size_t i = 0; i < n && w->valid; ++i) {
        unsigned char c = (unsigned char)p[i];
        if (c == '"' || c == '\\') { put(w, "\\", 1); put(w, p + i, 1); }
        else if (c < 32) {
            char escaped[] = {'\\', 'u', '0', '0', hex[c >> 4], hex[c & 15]};
            put(w, escaped, sizeof(escaped));
        } else put(w, p + i, 1);
    }
    put(w, "\"", 1);
}
static void encode(writer *w, const lie_tool_call *call) {
    put(w, "{", 1);
    for (size_t i = 0; i < call->argument_count && w->valid; ++i) {
        lie_tool_argument_view a;
        if (!lie_tool_argument_view_init(call->arguments + i, &a)) { w->valid = false; break; }
        if (i) put(w, ",", 1);
        quote(w, a.name, a.name_bytes); put(w, ":", 1);
        if (a.is_string) quote(w, a.value, a.value_bytes);
        else put(w, a.value, a.value_bytes);
    }
    put(w, "}", 1);
}
bool lie_tool_arguments_json(const lie_tool_call *call, char **out, size_t *bytes) {
    if (!out || *out || !bytes || !lie_tool_arguments_valid(call)) return false;
    writer measured = {.valid = true}; encode(&measured, call);
    if (!measured.valid) return false;
    char *text = malloc(measured.n + 1u); if (!text) return false;
    writer written = {.out = text, .valid = true}; encode(&written, call);
    if (!written.valid || written.n != measured.n) { free(text); return false; }
    text[written.n] = 0;
    *out = text; *bytes = written.n; return true;
}
