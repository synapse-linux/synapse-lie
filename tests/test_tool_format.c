/* SPDX-License-Identifier: MIT */
/* HOST NOT-INFERENCE: shared format selection, rendering and atomic refusals. */
#include "lie/tool_format.h"
#include "lie/qwen_chat.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static const char schema[] = "{\"type\":\"object\",\"additionalProperties\":false,"
  "\"properties\":{\"path\":{\"type\":\"string\"}},\"required\":[\"path\"]}";
static const char strict[] = "{\"function\":{\"strict\":true}}";
static const char loose[] = "{\"function\":{\"strict\":false}}";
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
  p = select(tools, 1, 0); assert(p.format == LIE_TOOL_FORMAT_JSON && !p.constrained);
  p = select(tools, 1, 1); assert(p.format == LIE_TOOL_FORMAT_JSON && p.constrained && !p.strict[0]);
  rendering(tools[0], false, false); rendering(tools[0], true, true);
  const char *fallback[] = {
    "{\"$defs\":{\"args\":{\"type\":\"object\",\"properties\":{},\"additionalProperties\":false}},\"$ref\":\"#/$defs/args\"}",
    "{\"type\":\"object\",\"properties\":{\"x\":{\"type\":[\"string\",\"null\"]}},\"additionalProperties\":false,\"required\":[\"x\"]}",
    "{\"type\":\"object\",\"properties\":{\"x\":{\"anyOf\":[{\"type\":\"string\"},{\"type\":\"integer\"}]}},\"additionalProperties\":false,\"required\":[\"x\"]}",
    "{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"string\",\"const\":\"</parameter>\"}},\"additionalProperties\":false,\"required\":[\"x\"]}",
    "{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"string\",\"const\":\"\\u0000\"}},\"additionalProperties\":false,\"required\":[\"x\"]}"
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
