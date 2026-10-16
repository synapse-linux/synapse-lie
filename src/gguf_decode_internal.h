/* SPDX-License-Identifier: MIT */
#ifndef LIE_GGUF_DECODE_INTERNAL_H
#define LIE_GGUF_DECODE_INTERNAL_H
#include "lie/gguf_string.h"
#include "lie/status.h"
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static inline lie_status lie_gguf_decode_error(lie_error *error,
                                               lie_status status,
                                               const char *message) {
  if (error)
    snprintf(error->message, sizeof(error->message), "%s", message);
  return status;
}
static inline bool lie_gguf_decode_number(const unsigned char *data,
                                          size_t bytes, size_t *offset,
                                          unsigned width, uint64_t *out) {
  if (width > 8 || *offset > bytes || width > bytes - *offset)
    return false;
  uint64_t value = 0;
  for (unsigned i = 0; i < width; ++i)
    value |= (uint64_t)data[*offset + i] << (8 * i);
  *offset += width;
  *out = value;
  return true;
}
static inline bool lie_gguf_decode_string(const unsigned char *data,
                                          size_t bytes, size_t *offset,
                                          lie_gguf_string *out) {
  uint64_t length;
  if (!lie_gguf_decode_number(data, bytes, offset, 8, &length) ||
      length > bytes - *offset)
    return false;
  *out = (lie_gguf_string){(const char *)data + *offset, (size_t)length};
  *offset += (size_t)length;
  return true;
}
/* Each indexed entry starts with a lie_gguf_string. Callers own both entries
 * and the power-of-two, at-most-half-full table. Slots encode index + 1. */
static inline size_t lie_gguf_decode_slot(const size_t *slots, size_t capacity,
                                          const void *entries, size_t stride,
                                          const char *key, size_t bytes) {
  uint64_t hash = UINT64_C(14695981039346656037);
  for (size_t i = 0; i < bytes; ++i)
    hash = (hash ^ (unsigned char)key[i]) * UINT64_C(1099511628211);
  size_t slot = (size_t)hash & (capacity - 1);
  while (slots[slot]) {
    const lie_gguf_string *name =
        (const lie_gguf_string *)((const char *)entries +
                                  (slots[slot] - 1) * stride);
    if (name->bytes == bytes && !memcmp(name->data, key, bytes))
      break;
    slot = (slot + 1) & (capacity - 1);
  }
  return slot;
}
#endif
