/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 gufo contributors; C17 decoding/storage adaptation. */
#include "lie/gguf_metadata.h"
#include <limits.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
_Static_assert(sizeof(lie_gguf_string) == 16,
               "Qualified GGUF metadata ABI is 64-bit");
_Static_assert(sizeof(double) == 8 && sizeof(float) == 4,
               "GGUF requires IEEE-width floats");
typedef struct {
  lie_gguf_string key;
  lie_gguf_meta_value value;
} entry;
struct lie_gguf_metadata_store {
  lie_gguf_metadata_info info;
  entry *entries;
  size_t *index, capacity, initialized, committed;
};
typedef struct {
  const unsigned char *data;
  size_t bytes, at, budget;
  lie_gguf_metadata_store *store;
  bool allocation_failed;
} cursor;
static lie_status fail(lie_error *e, lie_status s, const char *message) {
  if (e)
    snprintf(e->message, sizeof(e->message), "%s", message);
  return s;
}
static bool number(cursor *c, unsigned bytes, uint64_t *out) {
  if (c->at > c->bytes || bytes > c->bytes - c->at)
    return false;
  uint64_t n = 0;
  for (unsigned i = 0; i < bytes; ++i)
    n |= (uint64_t)c->data[c->at + i] << (8 * i);
  c->at += bytes;
  *out = n;
  return true;
}
static bool string(cursor *c, lie_gguf_string *out) {
  uint64_t n;
  if (!number(c, 8, &n) || n > c->bytes - c->at)
    return false;
  *out = (lie_gguf_string){(const char *)c->data + c->at, (size_t)n};
  c->at += (size_t)n;
  return true;
}
static bool charge(cursor *c, uint64_t count, size_t width) {
  if (count > c->budget / width)
    return false;
  c->budget -= (size_t)count * width;
  return true;
}
static uint64_t hash(const char *p, size_t bytes) {
  uint64_t h = UINT64_C(14695981039346656037);
  for (size_t i = 0; i < bytes; ++i)
    h = (h ^ (unsigned char)p[i]) * UINT64_C(1099511628211);
  return h;
}
static size_t slot(const lie_gguf_metadata_store *s, const char *key,
                   size_t bytes) {
  size_t i = (size_t)hash(key, bytes) & (s->capacity - 1);
  while (s->index[i]) {
    const entry *e = s->entries + s->index[i] - 1;
    if (e->key.bytes == bytes && !memcmp(e->key.data, key, bytes))
      break;
    i = (i + 1) & (s->capacity - 1);
  }
  return i;
}
static bool scalar(cursor *c, uint32_t type, lie_gguf_meta_value *v) {
  static const unsigned widths[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
  uint64_t n = 0;
  if (type == 8) {
    lie_gguf_string text;
    if (!string(c, &text) || !charge(c, text.bytes, 1))
      return false;
    v->kind = LIE_GGUF_META_STRING;
    v->count = text.bytes;
    v->value.string = text.data;
    return true;
  }
  if (type > 12 || type == 9 || !number(c, widths[type], &n))
    return false;
  switch (type) {
  case 1: {
    uint8_t bits = (uint8_t)n;
    int8_t value;
    memcpy(&value, &bits, 1);
    v->kind = LIE_GGUF_META_I64;
    v->value.i64 = value;
    break;
  }
  case 3: {
    uint16_t bits = (uint16_t)n;
    int16_t value;
    memcpy(&value, &bits, 2);
    v->kind = LIE_GGUF_META_I64;
    v->value.i64 = value;
    break;
  }
  case 5: {
    uint32_t bits = (uint32_t)n;
    int32_t value;
    memcpy(&value, &bits, 4);
    v->kind = LIE_GGUF_META_I64;
    v->value.i64 = value;
    break;
  }
  case 11:
    v->kind = LIE_GGUF_META_I64;
    memcpy(&v->value.i64, &n, 8);
    break;
  case 6: {
    uint32_t bits = (uint32_t)n;
    float value;
    memcpy(&value, &bits, 4);
    v->kind = LIE_GGUF_META_F64;
    v->value.f64 = (double)value;
    break;
  }
  case 12:
    v->kind = LIE_GGUF_META_F64;
    memcpy(&v->value.f64, &n, 8);
    break;
  case 7:
    if (n > 1)
      return false;
    v->kind = LIE_GGUF_META_BOOL;
    v->value.boolean = (uint32_t)n;
    break;
  default:
    v->kind = LIE_GGUF_META_U64;
    v->value.u64 = n;
    break;
  }
  return true;
}
static bool array(cursor *c, lie_gguf_meta_value *v) {
  uint64_t type, count;
  if (!number(c, 4, &type) || !number(c, 8, &count) || type > 12 || type == 9)
    return false;
  static const unsigned widths[] = {1, 1, 2, 2, 4, 4, 4, 1, 8, 0, 8, 8, 8};
  if (count > (c->bytes - c->at) / widths[type] ||
      !charge(c, count, type == 8 ? 16 : 8))
    return false;
  v->array_type = (uint32_t)type;
  if (type == 0 || type == 1 || type == 2 || type == 3) {
    c->at += (size_t)count * widths[type];
    return true; /* Preserve legacy U64 zero alternative. */
  }
  v->count = (size_t)count;
  v->kind = type == 8                   ? LIE_GGUF_META_STRINGS
            : (type == 6 || type == 12) ? LIE_GGUF_META_F64S
            : (type == 5 || type == 11) ? LIE_GGUF_META_I64S
                                        : LIE_GGUF_META_U64S;
  size_t width = type == 8 ? sizeof(lie_gguf_string) : 8;
  void *values = count ? calloc((size_t)count, width) : NULL;
  if (count && !values) {
    c->allocation_failed = true;
    return false;
  }
  /* Publish before decoding so a truncated array still has a retained owner. */
  if (type == 8)
    v->value.strings = values;
  else if (v->kind == LIE_GGUF_META_F64S)
    v->value.float_array = values;
  else if (v->kind == LIE_GGUF_META_I64S)
    v->value.signed_array = values;
  else
    v->value.unsigned_array = values;
  c->store->info.owned_bytes += (size_t)count * width;
  for (size_t i = 0; i < (size_t)count; ++i) {
    if (type == 8) {
      lie_gguf_string *out = values;
      if (!string(c, out + i) || !charge(c, out[i].bytes, 1))
        return false;
    } else {
      lie_gguf_meta_value element = {0};
      if (!scalar(c, (uint32_t)type, &element))
        return false;
      if (v->kind == LIE_GGUF_META_F64S)
        ((double *)values)[i] = element.value.f64;
      else if (v->kind == LIE_GGUF_META_I64S)
        ((int64_t *)values)[i] = element.value.i64;
      else
        ((uint64_t *)values)[i] =
            type == 7 ? element.value.boolean : element.value.u64;
    }
  }
  return true;
}
void lie_gguf_metadata_close(lie_gguf_metadata_store **out) {
  if (!out || !*out)
    return;
  lie_gguf_metadata_store *s = *out;
  for (size_t i = 0; i < s->initialized; ++i) {
    lie_gguf_meta_value *v = &s->entries[i].value;
    switch (v->kind) {
    case LIE_GGUF_META_STRINGS:
      free((void *)v->value.strings);
      break;
    case LIE_GGUF_META_U64S:
      free((void *)v->value.unsigned_array);
      break;
    case LIE_GGUF_META_I64S:
      free((void *)v->value.signed_array);
      break;
    case LIE_GGUF_META_F64S:
      free((void *)v->value.float_array);
      break;
    default:
      break;
    }
  }
  free(s->index);
  free(s->entries);
  free(s);
  *out = NULL;
}
lie_status lie_gguf_metadata_parse(const void *data, size_t bytes,
                                   lie_gguf_metadata_store **out,
                                   lie_error *error) {
  if (!data || bytes < 24 || !out || *out)
    return fail(error, LIE_INVALID, "Invalid GGUF metadata source");
  if (memcmp(data, "GGUF", 4))
    return fail(error, LIE_INVALID, "Invalid GGUF magic header");
  cursor c = {
      .data = data, .bytes = bytes, .at = 4, .budget = 128u * 1024u * 1024u};
  uint64_t version, tensors, metadata;
  if (!number(&c, 4, &version) || (version != 2 && version != 3))
    return fail(error, LIE_INVALID, "Unsupported GGUF version");
  if (!number(&c, 8, &tensors) || !number(&c, 8, &metadata))
    return fail(error, LIE_INVALID, "Failed to read tensor/metadata counts");
  if (metadata > (bytes - c.at) / 13 || tensors > (bytes - c.at) / 32 ||
      !charge(&c, metadata, 104) || !charge(&c, tensors, 200))
    return fail(error, LIE_INVALID,
                "GGUF descriptor counts exceed file or memory limits");
  lie_gguf_metadata_store *s = calloc(1, sizeof(*s));
  if (!s)
    return fail(error, LIE_RESOURCE_LIMIT,
                "Cannot allocate GGUF metadata owner");
  *out = s;
  c.store = s;
  s->info = (lie_gguf_metadata_info){.version = (uint32_t)version,
                                     .alignment = 32,
                                     .tensor_count = tensors,
                                     .metadata_count = metadata,
                                     .owned_bytes = sizeof(*s)};
  s->capacity = 1;
  while (s->capacity < (size_t)metadata * 2)
    s->capacity *= 2;
  s->entries = metadata ? calloc((size_t)metadata, sizeof(entry)) : NULL;
  s->index = calloc(s->capacity, sizeof(size_t));
  if ((metadata && !s->entries) || !s->index)
    return fail(error, LIE_RESOURCE_LIMIT,
                "Cannot allocate GGUF metadata index");
  s->info.owned_bytes +=
      (size_t)metadata * sizeof(entry) + s->capacity * sizeof(size_t);
  for (size_t i = 0; i < (size_t)metadata; ++i) {
    entry *e = s->entries + i;
    s->initialized = i + 1;
    uint64_t type;
    if (!string(&c, &e->key) || !e->key.bytes || e->key.bytes > 65535 ||
        !charge(&c, e->key.bytes, 1) || !number(&c, 4, &type) || type > 12)
      return fail(error, LIE_INVALID, "Invalid GGUF metadata key/type");
    e->value.type = (uint32_t)type;
    if (!(type == 9 ? array(&c, &e->value)
                    : scalar(&c, (uint32_t)type, &e->value)))
      return fail(error, c.allocation_failed ? LIE_RESOURCE_LIMIT : LIE_INVALID,
                  c.allocation_failed
                      ? "Cannot allocate GGUF metadata array"
                      : "Malformed or truncated GGUF metadata value");
    if (e->key.bytes == 17 && !memcmp(e->key.data, "general.alignment", 17)) {
      uint64_t n = e->value.value.u64;
      if (e->value.kind != LIE_GGUF_META_U64 || !n || (n & (n - 1)) ||
          n > UINT32_MAX)
        return fail(error, LIE_INVALID, "Invalid GGUF alignment");
      s->info.alignment = n;
    }
    size_t bucket = slot(s, e->key.data, e->key.bytes);
    if (s->index[bucket])
      return fail(error, LIE_INVALID, "Duplicate GGUF metadata key");
    s->index[bucket] = i + 1;
    ++s->committed;
  }
  s->info.next_offset = c.at;
  s->info.remaining_budget = c.budget;
  return LIE_OK;
}
const lie_gguf_metadata_info *
lie_gguf_metadata_info_get(const lie_gguf_metadata_store *s) {
  return s ? &s->info : NULL;
}
size_t lie_gguf_metadata_size(const lie_gguf_metadata_store *s) {
  return s ? s->committed : 0;
}
const lie_gguf_meta_value *
lie_gguf_metadata_store_find(const lie_gguf_metadata_store *s, const char *key,
                             size_t bytes) {
  if (!s || !key || !s->index)
    return NULL;
  size_t i = slot(s, key, bytes), index = s->index[i];
  return index ? &s->entries[index - 1].value : NULL;
}
