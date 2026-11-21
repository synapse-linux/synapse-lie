// SPDX-License-Identifier: MIT
// Private typed binding of the shared C17 tool-format decision and programs.
#ifndef LIE_GUFO_TOOL_CONSTRAINTS_HPP
#define LIE_GUFO_TOOL_CONSTRAINTS_HPP
#include "lie/tool_format.h"
#include "src/core/json.hpp"
#include "src/core/json_constraint.hpp"
#include <cstring>
#include <stdexcept>
namespace lie_gufo {
inline lie_status select_tool_format(const lie_chat_tool *tools, size_t count,
    uint32_t required, const lie_tool_syntax *syntax, lie_tool_format_plan *out,
    lie_error *error) {
#if LIE_C17_SAMPLING
  constexpr auto preference = LIE_TOOL_FORMAT_AUTO;
#else
  constexpr auto preference = LIE_TOOL_FORMAT_JSON;
#endif
  return lie_tool_format_select(tools, count, required, syntax, preference, out, error);
}
inline std::shared_ptr<const gufo::sampling::JsonConstraint> generation_grammar(
    const lie_generation_constraints &o, const lie_tool_syntax *syntax) {
  using gufo::sampling::JsonConstraint;
  if (o.required_answer_close) {
    if (!o.thinking || (o.format != LIE_FORMAT_TEXT && o.format != LIE_FORMAT_JSON_OBJECT) ||
        o.schema_json || o.tool_count || o.required)
      throw std::invalid_argument("plain thinking answer required for this constraint");
#if LIE_C17_SAMPLING
    if (o.format == LIE_FORMAT_JSON_OBJECT)
      return JsonConstraint::ReasoningObject(o.required_answer_close, std::strlen(o.required_answer_close));
    return JsonConstraint::ReasoningText(o.required_answer_close, std::strlen(o.required_answer_close));
#else
    throw std::invalid_argument("plain thinking answer constraint requires the C17 sampler");
#endif
  }
  lie_tool_format_plan plan; lie_tool_format_plan_init(&plan); lie_error error{};
  if (select_tool_format(o.tools, o.tool_count, o.required, syntax, &plan, &error) != LIE_OK)
    throw std::invalid_argument(error.message);
  std::shared_ptr<const JsonConstraint> grammar;
  if (o.format == LIE_FORMAT_JSON_OBJECT) grammar = JsonConstraint::Object();
  else if (o.format == LIE_FORMAT_JSON_SCHEMA) {
    if (!o.schema_json) throw std::invalid_argument("missing JSON schema");
    grammar = JsonConstraint::Compile(gufo::json::parse(o.schema_json), o.strict != 0);
  }
  std::vector<JsonConstraint::Tool> tools;
  tools.reserve(o.tool_count);
  for (size_t i = 0; i < o.tool_count; ++i) {
    std::shared_ptr<const JsonConstraint> arguments;
    if (!lie_tool_format_strict(&plan, i)) arguments = JsonConstraint::Object();
    else {
      const auto schema = gufo::json::parse(o.tools[i].parameters_json);
#if LIE_C17_SAMPLING
      if (plan.format == LIE_TOOL_FORMAT_NATIVE)
        arguments = JsonConstraint::ToolParameters(schema, true, *syntax);
      else
#endif
        arguments = JsonConstraint::Compile(schema, true);
    }
    tools.emplace_back(o.tools[i].name, std::move(arguments));
  }
#if LIE_C17_SAMPLING
  if (plan.format == LIE_TOOL_FORMAT_NATIVE)
    grammar = JsonConstraint::WithNativeTools(std::move(grammar), std::move(tools),
                                             o.required != 0, o.parallel != 0, *syntax);
  else
#endif
    grammar = JsonConstraint::WithTools(std::move(grammar), std::move(tools), o.required != 0, o.parallel != 0);
  if (grammar && o.thinking) grammar = JsonConstraint::WithReasoning(std::move(grammar));
  return grammar;
}
}
#endif
