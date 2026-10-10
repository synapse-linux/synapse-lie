/* SPDX-License-Identifier: MIT */
#include "lie/tool_syntax.h"
#include <string.h>
bool lie_tool_syntax_valid(const lie_tool_syntax *s) {
  if (!s || s->abi_version != LIE_TOOL_SYNTAX_ABI || s->struct_bytes != sizeof(*s)) return false;
  const char *parts[] = {s->call_open, s->call_close, s->function_open,
    s->function_name_end, s->function_close, s->parameter_open,
    s->parameter_name_end, s->parameter_close, s->parameter_reserved};
  for (size_t i = 0; i < sizeof(parts) / sizeof(*parts); ++i) {
    if (!parts[i] || !parts[i][0]) return false;
    size_t bytes = 0;
    while (bytes <= LIE_TOOL_SYNTAX_BYTES && parts[i][bytes]) ++bytes;
    if (bytes > LIE_TOOL_SYNTAX_BYTES) return false;
  }
  return strstr(s->parameter_close, s->parameter_reserved) != NULL;
}
bool lie_tool_name_valid(const uint8_t *s, size_t bytes) {
  if (!s || !bytes || bytes > LIE_TOOL_NAME_BYTES) return false;
  for (size_t i = 0; i < bytes; ++i) {
    uint8_t c = s[i];
    if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' ||
          (i && ((c >= '0' && c <= '9') || c == '.' || c == '-')))) return false;
  }
  return true;
}
