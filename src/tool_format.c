/* SPDX-License-Identifier: MIT */
#include "lie/tool_format.h"
#include "lie/json_value.h"
#include "lie/schema_frontend.h"
#include "schema_text_policy.h"
#include <stdio.h>
#include <string.h>
_Static_assert(LIE_CHAT_MAX_TOOLS <= 128u, "tool strictness mask capacity");
void lie_tool_format_plan_init(lie_tool_format_plan *p) {
  if (p) *p = (lie_tool_format_plan){.abi_version = LIE_TOOL_FORMAT_ABI,
    .struct_bytes = sizeof(*p), .format = LIE_TOOL_FORMAT_JSON};
}
bool lie_tool_format_strict(const lie_tool_format_plan *p, size_t i) {
  return p && p->abi_version == LIE_TOOL_FORMAT_ABI && p->struct_bytes == sizeof(*p) &&
    i < LIE_CHAT_MAX_TOOLS && (p->strict[i / 64] & (UINT64_C(1) << (i % 64)));
}
static lie_status refuse(lie_error *e, lie_status status, const char *text) {
  if (e) snprintf(e->message, sizeof(e->message), "%s", text);
  return status;
}
static lie_status parse(const char *s, lie_json_value **out, lie_error *e) {
  lie_json_value_status status = lie_json_value_parse(s, strlen(s), NULL, NULL, out, NULL, NULL);
  if (status != LIE_JSON_VALUE_OK)
    return refuse(e, status == LIE_JSON_VALUE_RESOURCE ? LIE_RESOURCE_LIMIT : LIE_INVALID,
                  "invalid tool schema or definition");
  return LIE_OK;
}
static size_t bounded_length(const char *s) {
  size_t n = 0; while (n <= LIE_CHAT_BODY_BYTES && s[n]) ++n; return n;
}
lie_status lie_tool_format_select(const lie_chat_tool *tools, size_t count,
    uint32_t required, const lie_tool_syntax *syntax, lie_tool_format preference,
    lie_tool_format_plan *out, lie_error *e) {
  if (!out || out->abi_version != LIE_TOOL_FORMAT_ABI || out->struct_bytes != sizeof(*out) ||
      count > LIE_CHAT_MAX_TOOLS || (count && !tools) || required > 1 ||
      (required && !count) || (unsigned)preference > LIE_TOOL_FORMAT_NATIVE ||
      (syntax && !lie_tool_syntax_valid(syntax)))
    return refuse(e, LIE_INVALID, "invalid tool format selection");
  lie_tool_format_plan plan; lie_tool_format_plan_init(&plan);
  /* Optional/non-strict calls still need a syntactically valid argument
   * object. strict controls schema enforcement, not JSON well-formedness. */
  plan.constrained = count != 0; bool native = syntax && count; size_t total = 0;
  for (size_t i = 0; i < count; ++i) {
    const lie_chat_tool *tool = tools + i;
    const char *strings[] = {tool->name, tool->parameters_json, tool->definition_json};
    for (size_t j = 0; j < 3; ++j) {
      if (!strings[j]) return refuse(e, LIE_INVALID, "missing tool definition");
      size_t n = bounded_length(strings[j]);
      if (n > LIE_CHAT_BODY_BYTES || n > 4u * LIE_CHAT_BODY_BYTES - total)
        return refuse(e, LIE_INVALID, "tool definitions exceed their byte bound");
      total += n;
    }
    bool strict = false;
    if (*tool->definition_json) {
      lie_json_value *definition = NULL; lie_status rc = parse(tool->definition_json, &definition, e);
      if (rc != LIE_OK) return rc;
      const lie_json_value *f = lie_json_value_find(definition, "function", 8),
        *value = lie_json_value_find(f, "strict", 6);
      bool valid = !value || lie_json_value_type(value) == LIE_JSON_VALUE_NULL ||
                   lie_json_value_type(value) == LIE_JSON_VALUE_BOOL;
      strict = lie_json_value_boolean(value, false); lie_json_value_release(definition);
      if (!valid) return refuse(e, LIE_INVALID, "invalid constrained tool definition");
    }
    if (strict) { plan.strict[i / 64] |= UINT64_C(1) << (i % 64); plan.constrained = 1; }
    native &= strict && lie_tool_name_valid((const uint8_t *)tool->name, strlen(tool->name));
    lie_json_value *schema = NULL; lie_status rc = parse(tool->parameters_json, &schema, e);
    if (rc != LIE_OK) return rc;
    if (lie_schema_text_has_nul(tool->parameters_json, strlen(tool->parameters_json))) {
      lie_json_value_release(schema);
      return refuse(e, LIE_UNSUPPORTED, "tool schema contains unsupported U+0000");
    }
    native &= syntax && lie_schema_frontend_native_shape(schema, syntax);
    lie_json_value_release(schema);
  }
  if (preference == LIE_TOOL_FORMAT_NATIVE && !native)
    return refuse(e, LIE_UNSUPPORTED, "tool list requires JSON constraint syntax");
  if (native && preference != LIE_TOOL_FORMAT_JSON) plan.format = LIE_TOOL_FORMAT_NATIVE;
  *out = plan; if (e) e->message[0] = 0; return LIE_OK;
}
