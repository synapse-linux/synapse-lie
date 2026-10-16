/* SPDX-License-Identifier: MIT */
#ifndef LIE_GGUF_STRING_H
#define LIE_GGUF_STRING_H
#include <stddef.h>
typedef struct {
  const char *data;
  size_t bytes;
} lie_gguf_string;
#endif
