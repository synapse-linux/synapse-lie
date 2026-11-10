/* SPDX-License-Identifier: MIT */
#include "lie/reasoning.h"
#include <string.h>

lie_status lie_reasoning_effort_parse(const char *text,
                                     lie_reasoning_effort *out) {
  static const char *const names[] = {
      "none", "minimal", "low", "medium", "high", "xhigh"};
  if (!text || !out)
    return LIE_INVALID;
  for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
    if (!strcmp(text, names[i])) {
      *out = (lie_reasoning_effort)i;
      return LIE_OK;
    }
  }
  return LIE_INVALID;
}
