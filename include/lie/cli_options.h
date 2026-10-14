/* SPDX-License-Identifier: MIT */
#ifndef LIE_CLI_OPTIONS_H
#define LIE_CLI_OPTIONS_H

#include <stdbool.h>

/* Shared startup-only integer spelling and range check for core clients. */
bool lie_cli_uint(const char *text, unsigned minimum, unsigned maximum,
                  unsigned *value);

#endif
