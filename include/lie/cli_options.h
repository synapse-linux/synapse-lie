/* SPDX-License-Identifier: MIT */
#ifndef LIE_CLI_OPTIONS_H
#define LIE_CLI_OPTIONS_H

#include <stdbool.h>
#include "lie/executor.h"

/* Shared startup-only integer spelling and range check for core clients. */
bool lie_cli_uint(const char *text, unsigned minimum, unsigned maximum,
                  unsigned *value);

bool lie_cli_set_reasoning_budget(lie_reasoning_options *options, const char *text);
bool lie_cli_set_thinking(lie_reasoning_options *options, const char *text);

#endif
