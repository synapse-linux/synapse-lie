/* SPDX-License-Identifier: MIT */
/* HOST NOT-INFERENCE: shared format selection, rendering and atomic refusals. */
#include "lie/tool_format.h"
#include "lie/qwen_chat.h"
#include "lie/json_value.h"
#include "../src/schema_text_policy.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static const char schema[] = "{\"type\":\"object\",\"additionalProperties\":false,"
  "\"properties\":{\"path\":{\"type\":\"string\"}},\"required\":[\"path\"]}";
static const char strict[] = "{\"function\":{\"strict\":true}}";
static const char loose[] = "{\"function\":{\"strict\":false}}";
static bool decoded_nul(const lie_json_value *v) {
  size_t n = 0;
  const char *s = lie_json_value_string(v, &n);
  if (s && memchr(s, 0, n)) return true;
  s = lie_json_value_key(v, &n);
  if (s && memchr(s, 0, n)) return true;
  bool object = lie_json_value_type(v) == LIE_JSON_VALUE_OBJECT;
  if (object || lie_json_value_type(v) == LIE_JSON_VALUE_ARRAY)
    for (size_t i = 0; i < lie_json_value_size(v); ++i)
      if (decoded_nul(lie_json_value_at(v, object, i))) return true;
  return false;
}
static void nul_oracle(const char *json) {
  lie_json_value *v = NULL;
  assert(lie_json_value_parse(json, strlen(json), NULL, NULL, &v, NULL, NULL) == LIE_JSON_VALUE_OK);
  assert(lie_schema_text_has_nul(json, strlen(json)) == decoded_nul(v));
  lie_json_value_release(v);
}
static void nul_policy(void) {
  for (unsigned code = 0; code < 256; ++code) {
    char json[128];
    snprintf(json, sizeof(json), "{\"const\":\"\\u%04x\"}", code); nul_oracle(json);
    snprintf(json, sizeof(json), "{\"properties\":{\"a\\u%04xb\":{}}}", code); nul_oracle(json);
  }
  for (unsigned slashes = 1; slashes < 34; ++slashes) {
    char json[128]; const char *begin = "{\"enum\":[\"prefix";
    size_t n = strlen(begin); memcpy(json, begin, n);
    memset(json + n, '\\', slashes); n += slashes;
    memcpy(json + n, "u0000\"]}", 9); nul_oracle(json);
  }
  const char *mixed[] = {"{\"const\":\"\\u005cu0000\"}",
    "{\"const\":\"quote\\\"\\u0000\"}", "{\"const\":\"quote\\\"\\\\u0000\"}",
    "{\"$defs\":{\"x\":{\"enum\":[{\"x\":[\"\\u0000\"]}]}}}", "true"};
  for (size_t i = 0; i < sizeof(mixed)/sizeof(*mixed); ++i) nul_oracle(mixed[i]);
  const char prefix[] = "\"\\u0000";
  for (size_t n = 0; n <= sizeof(prefix) - 1; ++n) {
    char *span = malloc(n ? n : 1); assert(span); memcpy(span, prefix, n);
    assert(lie_schema_text_has_nul(span, n) == (n == sizeof(prefix) - 1)); free(span);
  }
  assert(!lie_schema_text_has_nul(NULL, 0));
  const char raw[] = {'"', 'x', 0, 'y', '"'};
  assert(lie_schema_text_has_nul(raw, sizeof(raw)));
}
static lie_tool_format_plan select(const lie_chat_tool *tools, size_t n, uint32_t required) {
  lie_tool_format_plan p; lie_tool_format_plan_init(&p);
  assert(lie_tool_format_select(tools, n, required, lie_qwen_tool_syntax(),
    LIE_TOOL_FORMAT_AUTO, &p, NULL) == LIE_OK);
  return p;
}
static void rendering(lie_chat_tool tool, bool required, bool guided) {
  lie_chat_message m = {LIE_CHAT_USER, "read", 4};
  lie_chat_template c = {.messages = &m, .count = 1, .tools = &tool,
    .tool_count = 1, .require_tool_call = required};
  lie_qwen_chat_options o; lie_qwen_chat_options_init(&o); size_t n = 0;
  assert(lie_qwen_chat_render(&c, &o, NULL, 0, &n, NULL) == LIE_BUFFER_SMALL);
  char *text = malloc(n + 1); assert(text);
  assert(lie_qwen_chat_render(&c, &o, text, n + 1, &n, NULL) == LIE_OK);
  assert((strstr(text, "For constrained function calls, use the JSON form") != NULL) == guided);
  assert((strstr(text, "You must call at least one available function.") != NULL) == required);
  assert(strstr(text, "<function=example_function_name>")); free(text);
}
int main(void) {
  nul_policy();
  lie_chat_tool tools[128]; for (size_t i = 0; i < 128; ++i) tools[i] = (lie_chat_tool){"read", "Read", schema, strict};
  lie_tool_format_plan p = select(tools, 128, 0);
  assert(p.format == LIE_TOOL_FORMAT_NATIVE && p.constrained &&
    p.strict[0] == UINT64_MAX && p.strict[1] == UINT64_MAX);
  assert(lie_tool_format_strict(&p, 127) && !lie_tool_format_strict(&p, 128));
  rendering(tools[0], false, false); rendering(tools[0], true, false);
  tools[63].definition_json = loose; tools[64].definition_json = loose;
  p = select(tools, 128, 0); assert(p.format == LIE_TOOL_FORMAT_JSON && p.constrained);
  assert(!lie_tool_format_strict(&p, 63) && !lie_tool_format_strict(&p, 64) && lie_tool_format_strict(&p, 127));
  tools[0].definition_json = loose; tools[0].parameters_json = "{\"type\":\"object\"}";
  p = select(tools, 1, 0); assert(p.format == LIE_TOOL_FORMAT_JSON && p.constrained && !p.strict[0]);
  p = select(tools, 1, 1); assert(p.format == LIE_TOOL_FORMAT_JSON && p.constrained && !p.strict[0]);
  rendering(tools[0], false, true); rendering(tools[0], true, true);
  const char *fallback[] = {
    "{\"$defs\":{\"args\":{\"type\":\"object\",\"properties\":{},\"additionalProperties\":false}},\"$ref\":\"#/$defs/args\"}",
    "{\"type\":\"object\",\"properties\":{\"x\":{\"type\":[\"string\",\"null\"]}},\"additionalProperties\":false,\"required\":[\"x\"]}",
    "{\"type\":\"object\",\"properties\":{\"x\":{\"anyOf\":[{\"type\":\"string\"},{\"type\":\"integer\"}]}},\"additionalProperties\":false,\"required\":[\"x\"]}",
    "{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"string\",\"const\":\"</parameter>\"}},\"additionalProperties\":false,\"required\":[\"x\"]}"
  };
  tools[0].definition_json = strict;
  for (size_t i = 0; i < sizeof(fallback)/sizeof(*fallback); ++i) {
    tools[0].parameters_json = fallback[i]; p = select(tools, 1, 1);
    assert(p.format == LIE_TOOL_FORMAT_JSON && p.constrained && lie_tool_format_strict(&p, 0));
    rendering(tools[0], true, true);
    lie_tool_format_plan saved = p;
    assert(lie_tool_format_select(tools, 1, 1, lie_qwen_tool_syntax(), LIE_TOOL_FORMAT_NATIVE, &p, NULL) == LIE_UNSUPPORTED);
    assert(!memcmp(&p, &saved, sizeof(p)));
  }
  tools[0].parameters_json = "{\"type\":\"object\",\"properties\":{\"x\":{\"const\":\"\\u0000\"}}}";
  for (unsigned mode = LIE_TOOL_FORMAT_AUTO; mode <= LIE_TOOL_FORMAT_NATIVE; ++mode)
    for (unsigned required = 0; required < 2; ++required)
      for (unsigned is_strict = 0; is_strict < 2; ++is_strict) {
        tools[0].definition_json = is_strict ? strict : loose;
        lie_tool_format_plan saved = p; lie_error error = {0};
        assert(lie_tool_format_select(tools, 1, required, lie_qwen_tool_syntax(),
          (lie_tool_format)mode, &p, &error) == LIE_UNSUPPORTED);
        assert(!memcmp(&p, &saved, sizeof(p)));
        assert(!strcmp(error.message, "tool schema contains unsupported U+0000"));
        lie_chat_message message = {LIE_CHAT_USER, "read", 4};
        lie_chat_template chat = {.messages=&message, .count=1, .tools=tools, .tool_count=1};
        lie_qwen_chat_options options; lie_qwen_chat_options_init(&options);
        options.tool_format = (lie_tool_format)mode;
        char dest[64] = "untouched"; size_t n = 99;
        assert(lie_qwen_chat_render(&chat, &options, dest, sizeof(dest), &n, &error) == LIE_UNSUPPORTED);
        assert(n == 99 && !strcmp(dest, "untouched"));
      }
  tools[0].definition_json = strict;
  tools[0].parameters_json = "{\"type\":\"object\",\"properties\":{\"x\":{\"const\":\"\\\\u0000\"}}}";
  p = select(tools, 1, 1); assert(p.constrained);
  tools[0].parameters_json = schema;
  lie_tool_format_plan_init(&p); lie_tool_format_plan saved = p; lie_error e;
  tools[0].definition_json = "{\"function\":{\"strict\":7}}";
  assert(lie_tool_format_select(tools, 1, 0, lie_qwen_tool_syntax(), LIE_TOOL_FORMAT_AUTO, &p, &e) == LIE_INVALID);
  assert(!memcmp(&p, &saved, sizeof(p)) && e.message[0]);
  tools[0].definition_json = strict; tools[0].parameters_json = "not JSON";
  assert(lie_tool_format_select(tools, 1, 0, lie_qwen_tool_syntax(), LIE_TOOL_FORMAT_AUTO, &p, NULL) == LIE_INVALID);
  assert(!memcmp(&p, &saved, sizeof(p)));
  assert(lie_tool_format_select(NULL, 0, 1, lie_qwen_tool_syntax(), LIE_TOOL_FORMAT_AUTO, &p, NULL) == LIE_INVALID);
  assert(lie_tool_format_select(NULL, 0, 0, NULL, LIE_TOOL_FORMAT_AUTO, &p, NULL) == LIE_OK);
  assert(!p.constrained && p.format == LIE_TOOL_FORMAT_JSON);
  puts("Shared tool format policy/rendering: HOST NOT-INFERENCE");
}
