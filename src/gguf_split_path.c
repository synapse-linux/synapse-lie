/* SPDX-License-Identifier: MIT */
#include "lie/gguf_split_path.h"
#include "gguf_decode_internal.h"
#include <stdlib.h>
static bool digit(char c) { return c >= '0' && c <= '9'; }
lie_status lie_gguf_split_path_parse(const char *path, lie_gguf_split_name *out,
                                     lie_error *e) {
  if (!path || !out)
    return lie_gguf_decode_error(e, LIE_INVALID, "Invalid split GGUF path");
  const char *file = strrchr(path, '/');
  file = file ? file + 1 : path;
  size_t bytes = strlen(file);
  if (bytes < 5 || memcmp(file + bytes - 5, ".gguf", 5))
    goto invalid;
  for (size_t i = 0; i < bytes; ++i)
    if (file[i] == '\n' || file[i] == '\r')
      goto invalid;
  size_t end = bytes - 5, at = end;
  while (at && digit(file[at - 1]))
    --at;
  size_t count_width = end - at;
  if (!count_width || at < 4 || memcmp(file + at - 4, "-of-", 4))
    goto invalid;
  end = at - 4;
  at = end;
  while (at && digit(file[at - 1]))
    --at;
  size_t index_width = end - at;
  if (!index_width || !at || file[at - 1] != '-')
    goto invalid;
  *out = (lie_gguf_split_name){(size_t)(file - path), at - 1, index_width,
                               count_width};
  return LIE_OK;
invalid:
  return lie_gguf_decode_error(
      e, LIE_INVALID,
      "Split GGUF filename does not match <name>-00001-of-00002.gguf");
}
lie_status lie_gguf_split_path_format(const char *path,
                                      const lie_gguf_split_name *name,
                                      uint32_t index, uint32_t count,
                                      char **out, lie_error *e) {
  if (!path || !name || !out || *out || !count || index >= count)
    return lie_gguf_decode_error(e, LIE_INVALID,
                                 "Invalid split GGUF path destination");
  lie_gguf_split_name parsed;
  lie_status status = lie_gguf_split_path_parse(path, &parsed, e);
  if (status != LIE_OK)
    return status;
  if (parsed.directory_bytes != name->directory_bytes ||
      parsed.prefix_bytes != name->prefix_bytes ||
      parsed.index_width != name->index_width ||
      parsed.count_width != name->count_width)
    return lie_gguf_decode_error(e, LIE_INVALID,
                                 "Split GGUF path view changed");
  char number[16], total[16];
  int n = snprintf(number, sizeof(number), "%u", index + 1),
      c = snprintf(total, sizeof(total), "%u", count);
  size_t nw = (size_t)n > name->index_width ? (size_t)n : name->index_width;
  size_t cw = (size_t)c > name->count_width ? (size_t)c : name->count_width;
  size_t head = name->directory_bytes + name->prefix_bytes;
  if (head > SIZE_MAX - 11 || nw > SIZE_MAX - head - 11 ||
      cw > SIZE_MAX - head - 11 - nw)
    return lie_gguf_decode_error(e, LIE_RESOURCE_LIMIT,
                                 "Split GGUF path exceeds address limits");
  size_t bytes = head + 1 + nw + 4 + cw + 5;
  char *value = malloc(bytes + 1);
  if (!value)
    return lie_gguf_decode_error(e, LIE_RESOURCE_LIMIT,
                                 "Cannot allocate split GGUF path");
  memcpy(value, path, head);
  size_t at = head;
  value[at++] = '-';
  memset(value + at, '0', nw - (size_t)n);
  at += nw - (size_t)n;
  memcpy(value + at, number, (size_t)n);
  at += (size_t)n;
  memcpy(value + at, "-of-", 4);
  at += 4;
  memset(value + at, '0', cw - (size_t)c);
  at += cw - (size_t)c;
  memcpy(value + at, total, (size_t)c);
  at += (size_t)c;
  memcpy(value + at, ".gguf", 6);
  *out = value;
  return LIE_OK;
}
