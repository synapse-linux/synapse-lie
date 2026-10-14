/* SPDX-License-Identifier: MIT */
#ifndef LIE_TOOL_SYNTAX_H
#define LIE_TOOL_SYNTAX_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_TOOL_SYNTAX_ABI 2u
#define LIE_TOOL_SYNTAX_BYTES 64u
#define LIE_TOOL_NAME_BYTES 128u
#define LIE_TOOL_SYNTAX_KEY_BYTES (4u + 9u * (LIE_TOOL_SYNTAX_BYTES + 1u))
/* Model-declared delimiters, independent of transport and numerical provider.
 * All strings are nonempty, NUL-terminated and at most 64 bytes. No escaping is
 * implicit. The parameter delimiter is consumed by both raw-string and typed
 * value rules. This contract represents one independent envelope per call;
 * grouped envelopes and per-parameter type flags require a separate format.
 * Borrowed immutable data must survive the construction call only. */
typedef struct {
  uint32_t abi_version, struct_bytes;
  const char *call_open, *call_close;
  const char *function_open, *function_name_end, *function_close;
  const char *parameter_open, *parameter_name_end, *parameter_close;
  /* The output parser's unquoted closing marker. It must be contained in
   * parameter_close. Raw values cannot contain it; typed JSON strings may. */
  const char *parameter_reserved;
} lie_tool_syntax;
bool lie_tool_syntax_valid(const lie_tool_syntax *);
/* Locale-neutral cache identity: big-endian ABI followed by nine byte-length
 * prefixed spellings. No addresses, padding, allocation or mutable global state.
 * The output array must have KEY_BYTES capacity and not overlap inputs/bytes.
 * False preserves both destinations. The result owns no borrowed storage. */
bool lie_tool_syntax_key(const lie_tool_syntax *,
                         uint8_t output[LIE_TOOL_SYNTAX_KEY_BYTES], size_t *bytes);
/* Conservative identifier subset matching the current native output parser:
 * ASCII letter/underscore first, then letters/digits/underscore/dot/hyphen. */
bool lie_tool_name_valid(const uint8_t *, size_t);
#ifdef __cplusplus
}
#endif
#endif
