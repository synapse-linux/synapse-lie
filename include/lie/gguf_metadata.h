/* SPDX-License-Identifier: MIT */
#ifndef LIE_GGUF_METADATA_H
#define LIE_GGUF_METADATA_H
#include "lie/gguf_string.h"
#include "lie/status.h"
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Decoded metadata ownership only: no tensor payload read, mapping, GPU or
 * model forward. Strings borrow the immutable source; numeric/string-view
 * arrays and lookup storage belong to the C17 owner. Close does not dereference
 * borrowed source bytes. No concurrent close/query. */
typedef struct lie_gguf_metadata_store lie_gguf_metadata_store;
typedef enum {
  LIE_GGUF_META_U64,
  LIE_GGUF_META_I64,
  LIE_GGUF_META_F64,
  LIE_GGUF_META_BOOL,
  LIE_GGUF_META_STRING,
  LIE_GGUF_META_STRINGS,
  LIE_GGUF_META_U64S,
  LIE_GGUF_META_I64S,
  LIE_GGUF_META_F64S
} lie_gguf_meta_kind;
typedef struct {
  uint32_t type,
      array_type; /* Original GGUF tags; kind describes normalized storage. */
  lie_gguf_meta_kind kind;
  size_t count;
  union {
    uint64_t u64;
    int64_t i64;
    double f64;
    uint32_t boolean;
    const char *string;
    const lie_gguf_string *strings;
    const uint64_t *unsigned_array;
    const int64_t *signed_array;
    const double *float_array;
  } value;
} lie_gguf_meta_value;
typedef struct {
  uint32_t version;
  uint64_t alignment, tensor_count, metadata_count;
  size_t next_offset, remaining_budget, owned_bytes;
} lie_gguf_metadata_info;
/* Pinned Qwen reader compatibility: v2/v3; 128MiB descriptor charge budget,
 * metadata104/tensor200/string-view16 bytes on the qualified 64-bit ABI.
 * uint8/int8/uint16/int16 arrays are skipped and retain the legacy scalar-U64
 * zero alternative. This quirk is preserved, not generalized into new policy.
 * A failed parse may return a partial owner; close every non-null output. */
/* Scalar compatibility projections; output is untouched on refusal. */
bool lie_gguf_metadata_as_u64(const lie_gguf_meta_value *, uint64_t *);
bool lie_gguf_metadata_as_u32(const lie_gguf_meta_value *, uint32_t *);
lie_status lie_gguf_metadata_parse(const void *, size_t,
                                   lie_gguf_metadata_store **, lie_error *);
void lie_gguf_metadata_close(lie_gguf_metadata_store **);
const lie_gguf_metadata_info *
lie_gguf_metadata_info_get(const lie_gguf_metadata_store *);
const lie_gguf_meta_value *
lie_gguf_metadata_store_find(const lie_gguf_metadata_store *, const char *,
                             size_t);
size_t lie_gguf_metadata_size(const lie_gguf_metadata_store *);
#ifdef __cplusplus
}
#endif
#endif
