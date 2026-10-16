/* SPDX-License-Identifier: MIT */
#ifndef LIE_GGUF_TENSOR_STORE_H
#define LIE_GGUF_TENSOR_STORE_H
#include "lie/gguf_metadata.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Immutable descriptors only. Names and payloads borrow their source mapping.
 * The C17 store owns records, inline dimensions and the lookup table. No
 * payload reads, conversion, device access or numerical model forward. */
typedef struct lie_gguf_tensor_store lie_gguf_tensor_store;
typedef struct {
  lie_gguf_string name;
  uint64_t dimensions[8];
  uint32_t rank, type;
  uint64_t offset, elements;
  const void *data;
  size_t size_bytes;
} lie_gguf_tensor_record;
/* metadata must describe this same immutable source. Preserves the selected
 * Qwen reader's types, rank1..8, geometry/extent/alignment checks and accepted
 * overlapping tensors. Descriptor charges were reserved by metadata parsing.
 * Any non-null output, including failed partial construction, must be closed.
 * Queries require successful parse/append and exclusive access during mutation.
 */
lie_status lie_gguf_tensor_store_parse(const void *, size_t,
                                       const lie_gguf_metadata_info *,
                                       lie_gguf_tensor_store **, lie_error *);
/* Split assembly: reserve once, append shards in their original order. Shard
 * mappings must remain alive. Duplicate names fail with a retained partial
 * destination; close it before retrying construction. No payload is copied. */
lie_status lie_gguf_tensor_store_create(size_t, lie_gguf_tensor_store **,
                                        lie_error *);
lie_status lie_gguf_tensor_store_append(lie_gguf_tensor_store *,
                                        const lie_gguf_tensor_store *,
                                        lie_error *);
void lie_gguf_tensor_store_close(lie_gguf_tensor_store **);
/* Includes actually allocated partial records/index; no borrowed payload. */
size_t lie_gguf_tensor_store_owned_bytes(const lie_gguf_tensor_store *);
size_t lie_gguf_tensor_store_count(const lie_gguf_tensor_store *);
const lie_gguf_tensor_record *
lie_gguf_tensor_store_records(const lie_gguf_tensor_store *, size_t *);
const lie_gguf_tensor_record *
lie_gguf_tensor_store_find(const lie_gguf_tensor_store *, const char *, size_t);
#ifdef __cplusplus
}
#endif
#endif
