// SPDX-License-Identifier: MIT
#ifndef LIE_GUFO_CHAT_HPP
#define LIE_GUFO_CHAT_HPP
#include "lie/executor.h"
#include "lie/chat_history.h"
#include "lie/tool_arguments.h"
#include "src/core/json.hpp"
#include "src/models/qwen/chat_template.hpp"
#include <cstring>
#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>
namespace lie_gufo {
inline bool native_identifier(std::string_view text) {
    if (text.empty() || text.size() > 128) return false;
    for (unsigned char c : text)
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
              (c >= '0' && c <= '9') || c == '_' || c == '-')) return false;
    return true;
}
inline bool native_argument_safe(const lie_tool_argument_view &a) {
    const std::string_view name(a.name, a.name_bytes), value(a.value, a.value_bytes);
    return native_identifier(name) && value.find('\0') == std::string_view::npos &&
           value.find("</parameter>") == std::string_view::npos &&
           value.find("<tool_call>") == std::string_view::npos &&
           value.find("</tool_call>") == std::string_view::npos &&
           value.find("</function>") == std::string_view::npos;
}
struct Chat {
    std::vector<gufo::tokenization::ChatMessage> messages;
    std::vector<gufo::tokenization::ChatTool> tools;
};
// Qwen's pinned template omits call IDs and requires leading system messages.
// Select its stable system/correlation view after attaching images by ORIGINAL
// message index. Entire message objects move, including their attached media.
inline bool order_tool_results(Chat &chat, const lie_chat_template &input) {
    std::array<size_t, LIE_CHAT_MAX_MESSAGES> order;
    if (chat.messages.size() != input.count ||
        !lie_chat_render_order(&input, LIE_CHAT_ORDER_LEADING_SYSTEM,
                               order.data(), order.size())) return false;
    bool changed = false;
    for (size_t i = 0; i < input.count; ++i) changed |= order[i] != i;
    if (!changed) return true;
    using gufo::tokenization::ChatMessage;
    static_assert(std::is_nothrow_move_constructible_v<ChatMessage>);
    std::vector<ChatMessage> messages;
    messages.reserve(input.count); // Allocation precedes any move.
    for (size_t i = 0; i < input.count; ++i)
        messages.push_back(std::move(chat.messages[order[i]]));
    chat.messages.swap(messages);
    return true;
}
// The shared C17 plan selects native calls or the JSON compatibility format.
// Add JSON guidance only for that format. This guides syntax, never requested
// function names, argument values, call counts or model decisions.
// Apply after attaching images by their original LIE message indices.
inline bool guide_constrained_tools(Chat &chat, bool required = false, bool native = false) {
    bool constrained = required;
    try {
        for (const auto &tool : chat.tools) {
            if (tool.definition_json.empty()) continue;
            const auto definition = gufo::json::parse(tool.definition_json);
            const auto *function = definition.find("function");
            const auto *strict = function ? function->find("strict") : nullptr;
            if (strict && !strict->is_null()) {
                if (!strict->is_bool()) return false;
                constrained |= strict->as_bool();
            }
        }
    } catch (const std::invalid_argument &) {
        return false;
    } catch (const std::runtime_error &) {
        return false;
    }
    if (!constrained || native) return true;
    constexpr const char *instruction =
        "For constrained function calls, use the JSON form "
        "<tool_call>{\"name\":\"function_name\",\"arguments\":{...}}</tool_call>. "
        "This replaces the XML function and parameter blocks described above. "
        "Arguments must satisfy the selected function's schema.";
    using gufo::tokenization::ChatRole;
    if (!chat.messages.empty() && (chat.messages.front().role == ChatRole::kSystem ||
                                  chat.messages.front().role == ChatRole::kDeveloper)) {
        chat.messages.front().content += "\n\n";
        chat.messages.front().content += instruction;
    } else {
        chat.messages.insert(chat.messages.begin(), {ChatRole::kSystem, instruction});
    }
    return true;
}
inline void reasoning_options(gufo::tokenization::ChatTemplateOptions &options,
                              const lie_chat_template &input) {
  using gufo::tokenization::QwenReasoningEffort;
  options.enable_thinking = input.reasoning.mode == LIE_THINKING_ON;
  options.preserve_thinking = !input.reasoning.discard_history;
  options.reasoning_effort =
      input.reasoning.effort == LIE_REASONING_MEDIUM
          ? QwenReasoningEffort::kMedium
      : input.reasoning.effort == LIE_REASONING_LOW ||
              input.reasoning.effort == LIE_REASONING_MINIMAL
          ? QwenReasoningEffort::kLow
          : QwenReasoningEffort::kXHigh;
}
// Pure translation of LIE-owned data. No HTTP parsing, scheduling or model work.
inline std::optional<Chat> translate_chat(const lie_chat_template &input) {
    using namespace gufo::tokenization;
    if (!input.messages || !input.count || input.count>LIE_CHAT_MAX_MESSAGES ||
        input.tool_count>LIE_CHAT_MAX_TOOLS || (input.tool_count && !input.tools) ||
        input.require_tool_call>1 || (input.require_tool_call && !input.tool_count)) return std::nullopt;
    constexpr size_t bound=4*LIE_CHAT_BODY_BYTES;
    size_t total=0;
    auto string_ok=[&](const char *s) {
        if (!s) return false;
        size_t n=strnlen(s,bound+1);
        if (n>bound-total) return false;
        total+=n; return true;
    };
    Chat out;
    for (size_t i=0;i<input.count;++i) {
        const auto &msg=input.messages[i];
        if (!msg.content || msg.bytes>bound-total || msg.role<LIE_CHAT_SYSTEM || msg.role>LIE_CHAT_TOOL) return std::nullopt;
        total+=msg.bytes;
        ChatRole role=msg.role==LIE_CHAT_SYSTEM?ChatRole::kSystem:msg.role==LIE_CHAT_USER?ChatRole::kUser:
                      msg.role==LIE_CHAT_TOOL?ChatRole::kTool:ChatRole::kAssistant;
        ChatMessage m(role,std::string(msg.content,msg.bytes));
        if (input.details) {
            const auto &d=input.details[i];
            if (d.call_count>LIE_CHAT_MAX_CALLS || (d.call_count && (!d.calls || msg.role!=LIE_CHAT_ASSISTANT))) return std::nullopt;
            if (d.reasoning_content) {
              if (msg.role != LIE_CHAT_ASSISTANT ||
                  !string_ok(d.reasoning_content))
                return std::nullopt;
              m.thought = d.reasoning_content;
            }
            if (d.name) { if (!string_ok(d.name)) return std::nullopt; m.name=d.name; }
            if (d.tool_call_id) { if (!string_ok(d.tool_call_id)) return std::nullopt; m.tool_call_id=d.tool_call_id; }
            for (size_t k=0;k<d.call_count;++k) {
                const auto &call=d.calls[k];
                if (!string_ok(call.id) || !string_ok(call.name) ||
                    !native_identifier(call.name) ||
                    !lie_tool_arguments_valid(&call)) return std::nullopt;
                ChatMessage::ToolCall c; c.id=call.id; c.name=call.name;
                for (size_t j=0;j<call.argument_count;++j) {
                    lie_tool_argument_view a;
                    if (!lie_tool_argument_view_init(call.arguments+j,&a) ||
                        !native_argument_safe(a) || a.name_bytes>bound-total)
                        return std::nullopt;
                    total+=a.name_bytes;
                    if (a.value_bytes>bound-total) return std::nullopt;
                    total+=a.value_bytes;
                    c.arguments.push_back({std::string(a.name,a.name_bytes),
                                           std::string(a.value,a.value_bytes),a.is_string});
                }
                m.tool_calls.push_back(std::move(c));
            }
        }
        if (msg.role==LIE_CHAT_TOOL && m.tool_call_id.empty()) return std::nullopt;
        out.messages.push_back(std::move(m));
    }
    for (size_t i=0;i<input.tool_count;++i) {
        const auto &t=input.tools[i];
        if (!string_ok(t.name) || !string_ok(t.description) || !string_ok(t.parameters_json) || !string_ok(t.definition_json)) return std::nullopt;
        out.tools.push_back({t.name,t.description,t.parameters_json,t.definition_json});
    }
    return out;
}
}
#endif
