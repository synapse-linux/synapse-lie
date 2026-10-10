/* SPDX-License-Identifier: MIT */
#ifndef LIE_SCHEMA_TEXT_POLICY_H
#define LIE_SCHEMA_TEXT_POLICY_H
#include <stdbool.h>
#include <stddef.h>
#include <string.h>

/* Admission guard for the current NUL-free semantic/history representation.
 * This is not a JSON validator or a schema compiler. Scan bounded JSON text
 * for actual NUL or a string escape that decodes to U+0000, including keys.
 * Escaped backslashes remain literal: "\\\\u0000" is representable.
 * The generic length-aware JSON/grammar primitives keep their full domain.
 * This does not prohibit a generic string schema from allowing U+0000; that
 * broader generation/history contract still requires length-aware storage. */
static inline bool lie_schema_text_has_nul(const char *text, size_t bytes) {
  bool quoted = false;
  for (size_t i = 0; i < bytes; ++i) {
    if (!text[i]) return true;
    if (text[i] == '"') quoted = !quoted;
    else if (quoted && text[i] == '\\' && i + 1 < bytes) {
      ++i;
      if (!text[i]) return true;
      if (text[i] == 'u' && bytes - i >= 5 &&
          !memcmp(text + i + 1, "0000", 4)) return true;
    }
  }
  return false;
}
#endif
