/* SPDX-License-Identifier: MIT */
#ifndef LIE_GGUF_READER_H
#define LIE_GGUF_READER_H
#include "lie/gguf_tensor_store.h"
#ifdef __cplusplus
extern "C" {
#endif
/* C17 Qwen-compatible source root: immutable memory or read-only mapped single/
 * split GGUF. Owns mappings, shard tree, descriptors and regions; memory input
 * is borrowed. No payload read/conversion/model checksum or device access. */
typedef struct lie_gguf_reader lie_gguf_reader;
typedef struct {
  const void *data;
  size_t size;
  int file_descriptor;
} lie_gguf_region;
typedef struct {
  uint32_t version;
  uint64_t alignment;
  const void *data;
  size_t size;
} lie_gguf_reader_info;
/* Outputs must start NULL. Publish before acquiring OS resources; any non-null
 * failed output must be checked-closed. Open memory does not interpret split
 * metadata as a request to open files. Mutations/close require exclusive
 * access. Successful immutable views are borrowed until retirement begins. */
lie_status lie_gguf_reader_open(const char *, lie_gguf_reader **, lie_error *);
lie_status lie_gguf_reader_open_memory(const void *, size_t, lie_gguf_reader **,
                                       lie_error *);
/* Close child roots, then own mapping, then host metadata. Failed OS retirement
 * keeps the tree and *owner for retry. Reentry is refused. No reopen/remap. */
lie_status lie_gguf_reader_close(lie_gguf_reader **, lie_error *);
const lie_gguf_reader_info *lie_gguf_reader_info_get(const lie_gguf_reader *);
const lie_gguf_metadata_store *
lie_gguf_reader_metadata(const lie_gguf_reader *);
const lie_gguf_tensor_store *lie_gguf_reader_tensors(const lie_gguf_reader *);
const lie_gguf_region *lie_gguf_reader_regions(const lie_gguf_reader *,
                                               size_t *);
/* Actual host bookkeeping, including retained partial allocations and mapper
 * objects. Excludes borrowed/mapped payload bytes, libc allocator overhead and
 * OS page tables. Query outside mutation; no concurrent mutation/close. */
size_t lie_gguf_reader_owned_bytes(const lie_gguf_reader *);
#ifdef __cplusplus
}
#endif
#endif
