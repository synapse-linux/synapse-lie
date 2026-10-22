/* SPDX-License-Identifier: MIT */
#ifndef LIE_TOOL_FORMAT_H
#define LIE_TOOL_FORMAT_H
#include "lie/executor.h"
#include "lie/tool_syntax.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_TOOL_FORMAT_ABI 1u
typedef enum { LIE_TOOL_FORMAT_AUTO, LIE_TOOL_FORMAT_JSON,
               LIE_TOOL_FORMAT_NATIVE } lie_tool_format;
typedef struct {
  uint32_t abi_version, struct_bytes;
  lie_tool_format format;
  uint32_t constrained;
  uint64_t strict[2];
} lie_tool_format_plan;
void lie_tool_format_plan_init(lie_tool_format_plan *);
/* Shared request policy for rendering and sampling. AUTO prefers model-native
 * syntax for representable, entirely strict tool lists, otherwise exact JSON
 * schema constraints. Non-strict tools constrain the call envelope and generic
 * JSON object only; the client validates their argument schema and returns
 * recoverable tool errors. Strict argument schemas remain mandatory. Explicit
 * NATIVE refuses unsupported lists; it never silently relaxes strict schemas.
 * Schemas containing decoded U+0000 refuse in every mode: current output and
 * history strings cannot represent that value. Literal backslash-u0000 text
 * remains valid. Generic JSON/grammar primitives retain their wider domain.
 * No compilation, model access, threads or global state. Tools/syntax borrow
 * immutable normalized inputs. Output is tagged/initialized by the caller;
 * failures preserve it and publish an English error when supplied. */
lie_status lie_tool_format_select(const lie_chat_tool *, size_t count,
    uint32_t required, const lie_tool_syntax *, lie_tool_format preference,
    lie_tool_format_plan *, lie_error *);
bool lie_tool_format_strict(const lie_tool_format_plan *, size_t index);
#ifdef __cplusplus
}
#endif
#endif
