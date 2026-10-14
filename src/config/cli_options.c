/* SPDX-License-Identifier: MIT */
#include "lie/cli_options.h"
#include <errno.h>
#include <stdlib.h>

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
