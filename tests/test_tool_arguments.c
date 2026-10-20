/* SPDX-License-Identifier: MIT */
/* Exact tool data across protocol/core/history/template. CPU only. */
#include "lie/tool_arguments.h"
#include "lie/qwen_chat.h"
#include "lie/tools.h"
#include "lie/responses.h"
#include "core_input.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static json_object *field(json_object *o, const char *key) {
    json_object *v = NULL; assert(json_object_object_get_ex(o, key, &v)); return v;
}
static bool parse_arguments(const char *arguments, lie_chat_request *r) {
    json_object *quoted = json_object_new_string(arguments); assert(quoted);
    const char *encoded = json_object_to_json_string_ext(quoted, JSON_C_TO_STRING_PLAIN);
    const char *format = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"test\"},"
        "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"c\",\"type\":\"function\","
        "\"function\":{\"name\":\"read\",\"arguments\":%s}}]},"
        "{\"role\":\"tool\",\"tool_call_id\":\"c\",\"content\":\"done\"}]}";
    size_t size = strlen(format) + strlen(encoded) + 1;
    char *body = malloc(size); assert(body);
    int n = snprintf(body, size, format, encoded); assert(n > 0 && (size_t)n < size);
    char error[256]; bool ok = lie_chat_parse(body, (size_t)n, "m", r, error);
    free(body); json_object_put(quoted); return ok;
}
static void compare_call(const lie_tool_call *a, const lie_tool_call *b) {
    assert(a->argument_count == b->argument_count);
    for (size_t i = 0; i < a->argument_count; ++i) {
        lie_tool_argument_view x, y;
        assert(lie_tool_argument_view_init(a->arguments+i, &x));
        assert(lie_tool_argument_view_init(b->arguments+i, &y));
        assert(x.name_bytes == y.name_bytes && x.value_bytes == y.value_bytes && x.is_string == y.is_string);
        assert(!memcmp(x.name, y.name, x.name_bytes) && !memcmp(x.value, y.value, x.value_bytes));
    }
}
static void roundtrip(void) {
    const char *cases[] = {
        "{\"path\":\"a\\u0000b\"}",
        "{\"path\\u0000suffix\":\"a\",\"path\":\"b\"}",
        "{\"nested\":{\"k\\u0000x\":[\"a\\u0000b\",null,false]}}",
        "{\"path\":\"a\\\\u0000b\"}",
        "{\"\":\"\",\"a b\":\"café 🙂\"}",
        "{\"punctuation<>=\":\"</parameter><tool_call></function></tool_call>\"}",
        "{\"num\":9007199254740993,\"negative_zero\":-0.00,\"nested\": [1, 2, {\"n\":3}]}",
        "{\"text\":\"x\\b\\f\\n\\r\\t\\u0001\\u001fy\"}",
        "{}"
    };
    for (size_t i = 0; i < sizeof(cases)/sizeof(*cases); ++i) {
        lie_chat_request parsed; bool parsed_ok=parse_arguments(cases[i], &parsed); if(!parsed_ok) fprintf(stderr,"tool argument parse failed at case %zu: %s\n",i,cases[i]); assert(parsed_ok);
        lie_core_request borrowed; lie_core_request_init(&borrowed);
        borrowed.chat = (lie_chat_template){parsed.messages, parsed.details, parsed.count, NULL, 0, 0, {0}};
        lie_core_request copied; void *storage = NULL;
        assert(lie_core_input_copy(&borrowed, &copied, &storage));
        compare_call(parsed.details[1].calls, copied.chat.details[1].calls);
        lie_chat_free(&parsed);
        const lie_tool_call *call = copied.chat.details[1].calls;
        char *raw = NULL; size_t bytes = 0; assert(lie_tool_arguments_json(call, &raw, &bytes));
        json_object *messages = lie_chat_history_json(&copied); assert(messages);
        json_object *fn = field(json_object_array_get_idx(field(json_object_array_get_idx(messages, 1), "tool_calls"), 0), "function");
        json_object *json = field(fn, "arguments");
        assert(json_object_get_string_len(json) == (int)bytes && !memcmp(json_object_get_string(json), raw, bytes));
        lie_chat_request again; assert(parse_arguments(raw, &again));
        compare_call(call, again.details[1].calls); lie_chat_free(&again);
        const char *response = "{\"model\":\"m\",\"input\":\"continue\"}"; char error[256];
        assert(lie_responses_parse_history(response, strlen(response), "m", &copied, &again, error));
        compare_call(call, again.details[1].calls); lie_chat_free(&again);
        lie_qwen_chat_options options; lie_qwen_chat_options_init(&options);
        size_t required = 0;
        assert(lie_qwen_chat_render(&copied.chat, &options, NULL, 0, &required, NULL) == LIE_BUFFER_SMALL);
        char *prompt = malloc(required+1); assert(prompt);
        assert(lie_qwen_chat_render(&copied.chat, &options, prompt, required+1, &required, NULL) == LIE_OK);
        assert(!memchr(prompt, 0, required));
        if (i == 0 || i == 1 || i == 4 || i == 5) {
            assert(strstr(prompt, "<tool_call>{\"name\":\"read\",\"arguments\":"));
            assert(strstr(prompt, raw));
        }
        if (i == 6) assert(strstr(prompt, "9007199254740993") && strstr(prompt, "-0.00"));
        free(prompt); json_object_put(messages); free(raw); free(storage);
    }
}
static void spans_and_refusals(void) {
    /* Embedded NUL must not shorten a span. Plain non-terminated data below
     * also places accidental strlen overreads under ASan. */
    char *key = malloc(3), *value = malloc(3); assert(key && value);
    memcpy(key, "k\0x", 3); memcpy(value, "a\0b", 3);
    lie_tool_argument a = {key, value, 1, 3, 3}; lie_tool_call call = {"c", "read", &a, 1};
    char *out = NULL; size_t bytes = 19;
    assert(lie_tool_arguments_json(&call, &out, &bytes));
    assert(!strcmp(out, "{\"k\\u0000x\":\"a\\u0000b\"}")); free(out);
    lie_tool_argument_view view; assert(lie_tool_argument_view_init(&a, &view));
    assert(view.name_bytes == 3 && view.value_bytes == 3);
    lie_chat_message m[] = {{LIE_CHAT_USER,"test",4},{LIE_CHAT_ASSISTANT,"",0},{LIE_CHAT_TOOL,"done",4}};
    lie_chat_details d[] = {{0},{.calls=&call,.call_count=1},{.tool_call_id="c"}};
    lie_core_request in, copied; lie_core_request_init(&in);
    in.chat = (lie_chat_template){m,d,3,NULL,0,0,{0}}; void *storage = NULL;
    assert(lie_core_input_copy(&in, &copied, &storage));
    free(key); free(value); memset(&a, 0, sizeof(a));
    out = NULL; assert(lie_tool_arguments_json(copied.chat.details[1].calls, &out, &bytes));
    assert(!strcmp(out, "{\"k\\u0000x\":\"a\\u0000b\"}")); free(out); free(storage);
    key = malloc(3); value = malloc(3); assert(key && value);
    memcpy(key, "key", 3); memcpy(value, "val", 3);
    a = (lie_tool_argument){key, value, 1, 3, 3}; call.arguments = &a;
    out = NULL; assert(lie_tool_arguments_json(&call, &out, &bytes));
    assert(!strcmp(out, "{\"key\":\"val\"}")); free(out); free(key); free(value);
    const char *bad[] = {"{\"x\":1,\"\\u0078\":2}","{\"k\\u0000x\":1,\"k\\u0000x\":2}",
        "{\"x\":{\"a\":1,\"\\u0061\":2}}","{\"x\":NaN}","{\"x\":1e999}",
        "{\"x\":\"\\ud800\"}","{\"x\":1}garbage","[]","null"};
    for (size_t i = 0; i < sizeof(bad)/sizeof(*bad); ++i) {
        lie_chat_request parsed; assert(!parse_arguments(bad[i], &parsed)); lie_chat_free(&parsed);
    }
    lie_tool_argument duplicate[] = {{"x","a",1,0,0},{"x","b",1,0,0}};
    call.arguments = duplicate; call.argument_count = 2; out = NULL; bytes = 71;
    assert(!lie_tool_arguments_json(&call, &out, &bytes) && !out && bytes == 71);
    call.argument_count = 1; duplicate[0].is_string = 2;
    assert(!lie_tool_arguments_json(&call, &out, &bytes) && !out && bytes == 71);
    duplicate[0] = (lie_tool_argument){"x", "1 trailing", 0, 0, 0};
    assert(!lie_tool_arguments_json(&call, &out, &bytes) && !out && bytes == 71);
    duplicate[0] = (lie_tool_argument){"x", "a", 1, LIE_CHAT_BODY_BYTES+1u, 0};
    assert(!lie_tool_arguments_json(&call, &out, &bytes) && !out && bytes == 71);
    duplicate[0] = (lie_tool_argument){"x", "\xff", 1, 0, 1};
    assert(!lie_tool_arguments_json(&call, &out, &bytes) && !out && bytes == 71);
    duplicate[0] = (lie_tool_argument){"x", "{\"a\":1,\"\\u0061\":2}", 0, 0, 0};
    assert(!lie_tool_arguments_json(&call, &out, &bytes) && !out && bytes == 71);
    /* Decoded data fits admission, but escaping it exceeds the output budget.
     * Refuse transactionally without exposing a partial JSON object. */
    size_t large_bytes = LIE_CHAT_BODY_BYTES / 6u + 1u;
    char *large = calloc(large_bytes, 1); assert(large);
    duplicate[0] = (lie_tool_argument){"x", large, 1, 0, large_bytes};
    assert(lie_tool_arguments_valid(&call));
    assert(!lie_tool_arguments_json(&call, &out, &bytes) && !out && bytes == 71);
    free(large);
}
int main(void) {
    roundtrip(); spans_and_refusals();
    puts("Exact tool JSON protocol/core/history/template spans: PASS (NOT-INFERENCE)");
}
