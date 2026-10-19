/* SPDX-License-Identifier: MIT */
/* Selected Gufo GGUF tensor parsing/storage port; see MIT provenance. */
#include "lie/gguf_tensor_store.h"
#include "gguf_decode_internal.h"
#include "lie/gguf.h"
#include <stddef.h>
#include <stdlib.h>
_Static_assert(offsetof(lie_gguf_tensor_record, name) == 0,
               "Lookup key must be first");
struct lie_gguf_tensor_store {
  lie_gguf_tensor_record *records;
  size_t *index, capacity, reserved, count;
  bool valid;
};
static size_t slot(const lie_gguf_tensor_store *s, const char *name,
                   size_t bytes) {
  return lie_gguf_decode_slot(s->index, s->capacity, s->records,
                              sizeof(*s->records), name, bytes);
}
static lie_status fail(lie_error *e, lie_status status, const char *message) {
  return lie_gguf_decode_error(e, status, message);
}
lie_status lie_gguf_tensor_store_create(size_t count,
                                        lie_gguf_tensor_store **out,
                                        lie_error *e) {
  if (!out || *out)
    return fail(e, LIE_INVALID, "Invalid GGUF tensor store destination");
  if (count > SIZE_MAX / sizeof(lie_gguf_tensor_record) ||
      count > SIZE_MAX / (4 * sizeof(size_t)))
    return fail(e, LIE_RESOURCE_LIMIT,
                "GGUF tensor store exceeds address limits");
  lie_gguf_tensor_store *s = calloc(1, sizeof(*s));
  if (!s)
    return fail(e, LIE_RESOURCE_LIMIT, "Cannot allocate GGUF tensor store");
  *out = s;
  s->reserved = count;
  s->capacity = 1;
  while (s->capacity < count * 2)
    s->capacity *= 2;
  s->records = count ? calloc(count, sizeof(*s->records)) : NULL;
  s->index = calloc(s->capacity, sizeof(*s->index));
  if ((count && !s->records) || !s->index)
    return fail(e, LIE_RESOURCE_LIMIT,
                "Cannot allocate GGUF tensor descriptors");
  s->valid = true;
  return LIE_OK;
}
void lie_gguf_tensor_store_close(lie_gguf_tensor_store **out) {
  if (!out || !*out)
    return;
  lie_gguf_tensor_store *s = *out;
  free(s->index);
  free(s->records);
  free(s);
  *out = NULL;
}
/* Storage support is deliberately the selected Qwen subset. The shared core
 * geometry table also supports other model formats; that must not silently
 * broaden this reader's original acceptance policy. */
static bool selected_type(uint32_t type) {
  switch (type) {
  case LIE_GGUF_F32:
  case LIE_GGUF_F16:
  case LIE_GGUF_Q4_0:
  case LIE_GGUF_Q4_1:
  case LIE_GGUF_Q5_0:
  case LIE_GGUF_Q5_1:
  case LIE_GGUF_Q8_0:
  case LIE_GGUF_Q8_1:
  case LIE_GGUF_Q2_K:
  case LIE_GGUF_Q3_K:
  case LIE_GGUF_Q4_K:
  case LIE_GGUF_Q5_K:
  case LIE_GGUF_Q6_K:
  case LIE_GGUF_Q8_K:
  case LIE_GGUF_IQ2_XXS:
  case LIE_GGUF_IQ4_NL:
  case LIE_GGUF_IQ3_S:
  case LIE_GGUF_IQ4_XS:
  case LIE_GGUF_I32:
  case LIE_GGUF_BF16:
  case LIE_GGUF_MXFP4:
    return true;
  default:
    return false;
  }
}
lie_status lie_gguf_tensor_store_parse(const void *data, size_t bytes,
                                       const lie_gguf_metadata_info *metadata,
                                       lie_gguf_tensor_store **out,
                                       lie_error *e) {
  if (!data || bytes < 24 || !metadata ||
      (metadata->version != 2 && metadata->version != 3) ||
      metadata->next_offset < 24 || metadata->next_offset > bytes ||
      !metadata->alignment ||
      (metadata->alignment & (metadata->alignment - 1)) ||
      metadata->alignment > UINT32_MAX ||
      metadata->remaining_budget > 128u * 1024u * 1024u ||
      metadata->tensor_count > (bytes - metadata->next_offset) / 32 ||
      metadata->tensor_count > (128u * 1024u * 1024u) / 200)
    return fail(e, LIE_INVALID, "Invalid GGUF tensor descriptor source");
  lie_status status =
      lie_gguf_tensor_store_create((size_t)metadata->tensor_count, out, e);
  if (status != LIE_OK)
    return status;
  lie_gguf_tensor_store *s = *out;
  s->valid = false;
  const unsigned char *source = data;
  size_t at = metadata->next_offset, budget = metadata->remaining_budget;
  for (size_t i = 0; i < s->reserved; ++i) {
    lie_gguf_tensor_record *t = s->records + i;
    uint64_t rank, type;
    if (!lie_gguf_decode_string(source, bytes, &at, &t->name) ||
        !t->name.bytes || t->name.bytes > 65535 || t->name.bytes > budget)
      return fail(e, LIE_INVALID, "Invalid GGUF tensor name");
    budget -= t->name.bytes;
    if (!lie_gguf_decode_number(source, bytes, &at, 4, &rank) || !rank ||
        rank > 8)
      return fail(e, LIE_INVALID, "Invalid tensor dimensions count");
    t->rank = (uint32_t)rank;
    t->elements = 1;
    for (uint32_t dim = 0; dim < t->rank; ++dim) {
      if (!lie_gguf_decode_number(source, bytes, &at, 8, t->dimensions + dim))
        return fail(e, LIE_INVALID, "Truncated tensor dimensions");
      uint64_t n = t->dimensions[dim];
      if (!n || t->elements > UINT64_MAX / n)
        return fail(e, LIE_INVALID, "Invalid GGUF tensor shape");
      t->elements *= n;
    }
    if (!lie_gguf_decode_number(source, bytes, &at, 4, &type) ||
        type > UINT16_MAX || !selected_type((uint32_t)type))
      return fail(e, LIE_INVALID, "Unsupported GGUF tensor storage type");
    t->type = (uint32_t)type;
    uint32_t block, width;
    if (lie_gguf_type_geometry(t->type, &block, &width, e) != LIE_OK ||
        t->dimensions[0] % block || t->elements % block ||
        t->elements / block > SIZE_MAX / width)
      return fail(e, LIE_INVALID,
                  "Invalid GGUF tensor shape or storage extent");
    t->size_bytes = (size_t)(t->elements / block) * width;
    if (!t->size_bytes ||
        !lie_gguf_decode_number(source, bytes, &at, 8, &t->offset))
      return fail(e, LIE_INVALID, "Invalid GGUF tensor offset");
    size_t bucket = slot(s, t->name.data, t->name.bytes);
    if (s->index[bucket])
      return fail(e, LIE_INVALID, "Duplicate GGUF tensor name");
    s->index[bucket] = i + 1;
    ++s->count;
  }
  size_t padding = (size_t)((metadata->alignment - at % metadata->alignment) %
                            metadata->alignment);
  if (padding > bytes - at)
    return fail(e, LIE_INVALID, "Truncated GGUF payload alignment");
  size_t base = at + padding;
  for (size_t i = 0; i < s->count; ++i) {
    lie_gguf_tensor_record *t = s->records + i;
    if (t->offset % metadata->alignment || t->offset > bytes - base ||
        t->size_bytes > bytes - base - t->offset)
      return fail(e, LIE_INVALID, "Tensor extent or alignment is invalid");
    t->data = source + base + t->offset;
  }
  s->valid = true;
  return LIE_OK;
}
lie_status lie_gguf_tensor_store_append(lie_gguf_tensor_store *s,
                                        const lie_gguf_tensor_store *source,
                                        lie_error *e) {
  if (!s || !source || s == source || !s->valid || !source->valid ||
      source->count > s->reserved - s->count)
    return fail(e, LIE_INVALID, "Invalid split GGUF tensor append");
  s->valid = false;
  for (size_t i = 0; i < source->count; ++i) {
    const lie_gguf_tensor_record *t = source->records + i;
    size_t bucket = slot(s, t->name.data, t->name.bytes);
    if (s->index[bucket])
      return fail(e, LIE_INVALID, "Duplicate tensor across split GGUF shards");
    s->records[s->count] = *t;
    s->index[bucket] = ++s->count;
  }
  s->valid = true;
  return LIE_OK;
}
size_t lie_gguf_tensor_store_count(const lie_gguf_tensor_store *s) {
  return s ? s->count : 0;
}
const lie_gguf_tensor_record *
lie_gguf_tensor_store_records(const lie_gguf_tensor_store *s, size_t *count) {
  if (count)
    *count = s && s->valid ? s->count : 0;
  return s && s->valid ? s->records : NULL;
}
const lie_gguf_tensor_record *
lie_gguf_tensor_store_find(const lie_gguf_tensor_store *s, const char *name,
                           size_t bytes) {
  if (!s || !s->valid || !name)
    return NULL;
  size_t index = s->index[slot(s, name, bytes)];
  return index ? s->records + index - 1 : NULL;
}

size_t lie_gguf_tensor_store_owned_bytes(const lie_gguf_tensor_store *s) {
  if (!s)
    return 0;
  return sizeof(*s) + (s->records ? s->reserved * sizeof(*s->records) : 0) +
         (s->index ? s->capacity * sizeof(*s->index) : 0);
}
