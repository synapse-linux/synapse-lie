/* SPDX-License-Identifier: MIT */
#ifndef LIE_OUTPUT_H
#define LIE_OUTPUT_H
#include "lie/events.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Model output grammar binding. The currently selected providers use Qwen's
 * function tags. Neutral policy/result contracts permit other model bindings.
 * Bounded complete-turn validation; these helpers do not sample or execute.
 * Strings are NUL-terminated, borrowed for parse. Initialize the result to
 * zero; clear it before reuse. Failed parsing leaves that empty result
 * unchanged. */
/* Known names, call framing and argument JSON are always validated. Full
 * function-schema validation applies to strict:true tools; non-strict calls
 * reach the client for validation and recoverable tool-error feedback. */
typedef struct {
  const lie_chat_tool *tools;
  size_t tool_count;
  lie_tool_choice choice;
  bool parallel;
  const char *named;
} lie_output_policy;
typedef struct {
  char *text;
  size_t bytes, count;
  lie_output_call calls[LIE_CHAT_MAX_CALLS];
} lie_output_turn;
bool lie_output_parse(const lie_output_policy *, const char *, size_t,
                      bool completed, const char *identity, lie_output_turn *,
                      char error[256]);
void lie_output_turn_clear(lie_output_turn *);
/* Provisional append-only argument prefixes for the current model grammar.
 * May be incomplete JSON. Never execute these; only complete parse commits a
 * call. Initialize/clear the owned result as for lie_output_parse. */
bool lie_output_preview(const lie_output_policy *, const char *, size_t,
                        const char *identity, lie_output_turn *);
/* Checked streaming variant. A completed invalid frame reports the same
 * validation error as lie_output_parse instead of retracting its preview.
 * error is caller-owned, 256 bytes; provisional calls never authorize tools. */
bool lie_output_preview_checked(const lie_output_policy *, const char *, size_t,
                                const char *identity, lie_output_turn *,
                                char error[256]);
#ifdef __cplusplus
}
#endif
#endif
