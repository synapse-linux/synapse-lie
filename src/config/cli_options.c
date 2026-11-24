/* SPDX-License-Identifier: MIT */
#include "lie/cli_options.h"
#include "lie/core.h"
#include <errno.h>
#include <stdlib.h>
#include <string.h>

bool lie_cli_uint(const char *text, unsigned minimum, unsigned maximum,
                  unsigned *value) {
  if (!text || !value || minimum > maximum)
    return false;
  char *end;
  errno = 0;
  unsigned long parsed = strtoul(text, &end, 10);
  if (errno || !*text || *text == '-' || *end || parsed < minimum ||
      parsed > maximum)
    return false;
  *value = (unsigned)parsed;
  return true;
}

bool lie_cli_set_reasoning_budget(lie_reasoning_options *options, const char *text) {
  unsigned budget;
  if (!options || !text ||
      !lie_cli_uint(text, strcmp(text, "0") ? 1u : 0u, LIE_CORE_MAX_OUTPUT, &budget))
    return false;
  options->budget_tokens = budget;
  options->budget_set = 1;
  return true;
}

bool lie_cli_set_thinking(lie_reasoning_options *options, const char *text) {
  if (!options || !text) return false;
  if (!strcmp(text, "on")) options->mode = LIE_THINKING_ON;
  else if (!strcmp(text, "off")) options->mode = LIE_THINKING_OFF;
  else return false;
  return true;
}
