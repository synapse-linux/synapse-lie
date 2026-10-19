/* SPDX-License-Identifier: MIT */
/* Selected Gufo source-root/split orchestration port; see MIT provenance. */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#include "lie/gguf_reader.h"
#include "gguf_decode_internal.h"
#include "lie/file_mapping.h"
#include "lie/gguf_split_path.h"
#include <fcntl.h>
#include <stdlib.h>
#include <sys/stat.h>
struct lie_gguf_reader {
  lie_gguf_reader_info info;
  lie_file_mapping *mapping;
  lie_gguf_metadata_store *metadata_owner;
  const lie_gguf_metadata_store *metadata;
  lie_gguf_tensor_store *tensors;
  lie_gguf_region *regions;
  size_t region_count, region_capacity;
  lie_gguf_reader *first, **shards;
  size_t shard_count;
  bool ready, closing, busy;
};
static lie_status fail(lie_error *e, lie_status status, const char *message) {
  return lie_gguf_decode_error(e, status, message);
}
static lie_status create(lie_gguf_reader **out, lie_error *e) {
  if (!out || *out)
    return fail(e, LIE_INVALID, "Invalid retained GGUF reader output");
  lie_gguf_reader *r = calloc(1, sizeof(*r));
  if (!r)
    return fail(e, LIE_RESOURCE_LIMIT, "Cannot allocate GGUF source root");
  r->info.alignment = 32;
  *out = r;
  return LIE_OK;
}
static lie_status image(lie_gguf_reader *r, const void *data, size_t bytes,
                        int fd, lie_error *e) {
  r->info.data = data;
  r->info.size = bytes;
  lie_status s = lie_gguf_metadata_parse(data, bytes, &r->metadata_owner, e);
  if (s != LIE_OK)
    return s;
  r->metadata = r->metadata_owner;
  const lie_gguf_metadata_info *info = lie_gguf_metadata_info_get(r->metadata);
  r->info.version = info->version;
  r->info.alignment = info->alignment;
  s = lie_gguf_tensor_store_parse(data, bytes, info, &r->tensors, e);
  if (s != LIE_OK)
    return s;
  r->regions = calloc(1, sizeof(*r->regions));
  if (!r->regions)
    return fail(e, LIE_RESOURCE_LIMIT, "Cannot allocate GGUF source region");
  r->region_capacity = r->region_count = 1;
  r->regions[0] = (lie_gguf_region){data, bytes, fd};
  r->ready = true;
  return LIE_OK;
}
static lie_status single(lie_gguf_reader *r, const char *path, lie_error *e) {
  lie_status s = lie_file_mapping_open(path, O_RDONLY, &r->mapping, e);
  if (s != LIE_OK)
    return s;
  int fd = lie_file_mapping_descriptor(r->mapping);
  struct stat st;
  if (fstat(fd, &st) || st.st_size <= 0)
    return fail(e, LIE_INVALID, "Invalid or empty GGUF file");
  s = lie_file_mapping_map(r->mapping, (size_t)st.st_size, true, e);
  if (s != LIE_OK)
    return s;
  return image(r, lie_file_mapping_data(r->mapping, NULL), (size_t)st.st_size,
               fd, e);
}
static const lie_gguf_meta_value *value(const lie_gguf_reader *r,
                                        const char *key) {
  return lie_gguf_metadata_store_find(r->metadata, key, strlen(key));
}
static bool u64(const lie_gguf_reader *r, const char *key, uint64_t *out) {
  return lie_gguf_metadata_as_u64(value(r, key), out);
}
static bool u32(const lie_gguf_reader *r, const char *key, uint32_t *out) {
  return lie_gguf_metadata_as_u32(value(r, key), out);
}
static const lie_gguf_meta_value *architecture(const lie_gguf_reader *r) {
  const lie_gguf_meta_value *v = value(r, "general.architecture");
  return v && v->kind == LIE_GGUF_META_STRING ? v : NULL;
}
static lie_status split(lie_gguf_reader *r, const char *path, uint32_t count,
                        lie_error *e) {
  uint32_t number;
  uint64_t expected;
  if (!u32(r, "split.no", &number) || number >= count ||
      !u64(r, "split.tensors.count", &expected))
    return fail(e, LIE_INVALID, "Invalid split GGUF metadata");
  lie_gguf_split_name name;
  lie_status s = lie_gguf_split_path_parse(path, &name, e);
  if (s != LIE_OK)
    return s;
  // Retain the first parsed shard before any allocation of the parent array.
  lie_gguf_reader *first = calloc(1, sizeof(*first));
  if (!first)
    return fail(e, LIE_RESOURCE_LIMIT, "Cannot retain first GGUF shard");
  *first = *r;
  first->busy = false;
  memset(r, 0, sizeof(*r));
  r->info.alignment = 32;
  r->busy = true;
  r->first = first;
  r->shards = calloc(count, sizeof(*r->shards));
  if (!r->shards)
    return fail(e, LIE_RESOURCE_LIMIT, "Cannot allocate GGUF shard tree");
  r->shard_count = count;
  r->shards[number] = r->first;
  r->first = NULL;
  for (uint32_t i = 0; i < count; ++i) {
    if (r->shards[i])
      continue;
    s = create(r->shards + i, e);
    if (s != LIE_OK)
      return s;
    char *next = NULL;
    s = lie_gguf_split_path_format(path, &name, i, count, &next, e);
    if (s != LIE_OK)
      return s;
    s = single(r->shards[i], next, e);
    free(next);
    if (s != LIE_OK)
      return s;
  }
  const lie_gguf_meta_value *arch = architecture(r->shards[0]);
  size_t actual = 0, total_bytes = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const lie_gguf_reader *child = r->shards[i];
    uint32_t no, n;
    const lie_gguf_meta_value *other = architecture(child);
    if (!u32(child, "split.no", &no) || no != i ||
        !u32(child, "split.count", &n) || n != count ||
        child->info.version != r->shards[0]->info.version ||
        (other &&
         (!arch || other->count != arch->count ||
          memcmp(other->value.string, arch->value.string, arch->count))))
      return fail(e, LIE_INVALID, "Inconsistent split GGUF shard metadata");
    size_t tensors = lie_gguf_tensor_store_count(child->tensors);
    if (tensors > SIZE_MAX - actual ||
        child->info.size > SIZE_MAX - total_bytes)
      return fail(e, LIE_INVALID, "Split GGUF extent overflow");
    actual += tensors;
    total_bytes += child->info.size;
  }
  if (actual != expected)
    return fail(e, LIE_INVALID, "Split GGUF tensor count mismatch");
  r->info =
      (lie_gguf_reader_info){r->shards[0]->info.version,
                             r->shards[0]->info.alignment, NULL, total_bytes};
  r->metadata = r->shards[0]->metadata;
  s = lie_gguf_tensor_store_create(actual, &r->tensors, e);
  if (s != LIE_OK)
    return s;
  r->regions = calloc(count, sizeof(*r->regions));
  if (!r->regions)
    return fail(e, LIE_RESOURCE_LIMIT, "Cannot allocate split GGUF regions");
  r->region_capacity = count;
  for (uint32_t i = 0; i < count; ++i) {
    r->regions[r->region_count++] = r->shards[i]->regions[0];
    s = lie_gguf_tensor_store_append(r->tensors, r->shards[i]->tensors, e);
    if (s != LIE_OK)
      return s;
  }
  r->ready = true;
  return LIE_OK;
}
lie_status lie_gguf_reader_open(const char *path, lie_gguf_reader **out,
                                lie_error *e) {
  if (!path)
    return fail(e, LIE_INVALID, "Invalid GGUF source pathname");
  lie_status s = create(out, e);
  if (s != LIE_OK)
    return s;
  lie_gguf_reader *r = *out;
  r->busy = true;
  s = single(r, path, e);
  if (s == LIE_OK) {
    uint32_t count = 1;
    bool valid = u32(r, "split.count", &count);
    if (value(r, "split.count") && (!valid || !count || count > 65535))
      s = fail(e, LIE_INVALID, "Invalid GGUF split count");
    else if (count > 1)
      s = split(r, path, count, e);
  }
  r->ready = s == LIE_OK;
  r->busy = false;
  return s;
}
lie_status lie_gguf_reader_open_memory(const void *data, size_t bytes,
                                       lie_gguf_reader **out, lie_error *e) {
  if (!data || bytes < 24)
    return fail(e, LIE_INVALID, "Invalid memory buffer for GGUF");
  lie_status s = create(out, e);
  if (s != LIE_OK)
    return s;
  lie_gguf_reader *r = *out;
  r->busy = true;
  s = image(r, data, bytes, -1, e);
  r->ready = s == LIE_OK;
  r->busy = false;
  return s;
}
lie_status lie_gguf_reader_close(lie_gguf_reader **out, lie_error *e) {
  if (!out || !*out)
    return LIE_OK;
  lie_gguf_reader *r = *out;
  if (r->busy)
    return fail(e, LIE_INVALID, "GGUF reader mutation already in progress");
  r->busy = true;
  r->closing = true;
  lie_status s = lie_gguf_reader_close(&r->first, e);
  for (size_t i = 0; s == LIE_OK && i < r->shard_count; ++i)
    s = lie_gguf_reader_close(r->shards + i, e);
  if (s == LIE_OK)
    s = lie_file_mapping_close(&r->mapping, e);
  if (s != LIE_OK) {
    r->busy = false;
    return s;
  }
  lie_gguf_tensor_store_close(&r->tensors);
  lie_gguf_metadata_close(&r->metadata_owner);
  free(r->regions);
  free(r->shards);
  free(r);
  *out = NULL;
  return LIE_OK;
}
static bool usable(const lie_gguf_reader *r) {
  return r && r->ready && !r->busy && !r->closing;
}
const lie_gguf_reader_info *lie_gguf_reader_info_get(const lie_gguf_reader *r) {
  return usable(r) ? &r->info : NULL;
}
const lie_gguf_metadata_store *
lie_gguf_reader_metadata(const lie_gguf_reader *r) {
  return usable(r) ? r->metadata : NULL;
}
const lie_gguf_tensor_store *lie_gguf_reader_tensors(const lie_gguf_reader *r) {
  return usable(r) ? r->tensors : NULL;
}
const lie_gguf_region *lie_gguf_reader_regions(const lie_gguf_reader *r,
                                               size_t *count) {
  if (count)
    *count = usable(r) ? r->region_count : 0;
  return usable(r) ? r->regions : NULL;
}
size_t lie_gguf_reader_owned_bytes(const lie_gguf_reader *r) {
  if (!r)
    return 0;
  size_t bytes = sizeof(*r) + lie_file_mapping_owned_bytes(r->mapping) +
                 lie_gguf_tensor_store_owned_bytes(r->tensors);
  const lie_gguf_metadata_info *meta =
      lie_gguf_metadata_info_get(r->metadata_owner);
  if (meta)
    bytes += meta->owned_bytes;
  if (r->regions)
    bytes += r->region_capacity * sizeof(*r->regions);
  if (r->shards)
    bytes += r->shard_count * sizeof(*r->shards);
  bytes += lie_gguf_reader_owned_bytes(r->first);
  for (size_t i = 0; i < r->shard_count; ++i)
    bytes += lie_gguf_reader_owned_bytes(r->shards[i]);
  return bytes;
}
