/* SPDX-License-Identifier: MIT */
#ifndef LIE_GGUF_H
#define LIE_GGUF_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Immutable, bounded GGUFv3 catalog. No tensor payload reads, mmap, GPU
 * registration, conversion or full-model hash. Returned views are borrowed
 * until close. No global state; independent catalogs may be read concurrently. */
#define LIE_GGUF_HEADER_LIMIT (32u * 1024u * 1024u)
typedef struct lie_gguf_catalog lie_gguf_catalog;
typedef struct {
    char name[256];
    uint32_t type, rank;
    uint64_t ne[4], offset, bytes; /* offset relative to data_offset */
} lie_gguf_tensor;
typedef struct {
    const unsigned char *data; /* Encoded little-endian scalar/array contents. */
    size_t bytes;
    uint64_t count;
    uint32_t type, element_type;
} lie_gguf_value;
typedef struct {
    uint64_t file_bytes, catalog_bytes, data_offset, payload_bytes;
    uint32_t tensor_count, metadata_count, alignment;
} lie_gguf_info;
/* Linux: O_RDONLY|O_NOFOLLOW|O_NOATIME. Keeps its own fd until close; never
 * falls back to an atime-changing open. Identity is checked after reading. */
lie_status lie_gguf_catalog_open(const char *, lie_gguf_catalog **, lie_error *);
/* Bounded memory input for catalog consumers/CPU fixtures. file_bytes describes
 * logical tensor extents; a successful parse does NOT verify payload existence.
 * Copies the consumed catalog. Does not borrow input memory or allocate payload. */
lie_status lie_gguf_catalog_parse(const void *, size_t, uint64_t file_bytes,
                                lie_gguf_catalog **, lie_error *);
void lie_gguf_catalog_close(lie_gguf_catalog **);
lie_status lie_gguf_catalog_check_identity(const lie_gguf_catalog *, lie_error *);
const lie_gguf_info *lie_gguf_catalog_info(const lie_gguf_catalog *);
const lie_gguf_tensor *lie_gguf_tensor_at(const lie_gguf_catalog *, uint32_t);
const lie_gguf_tensor *lie_gguf_tensor_find(const lie_gguf_catalog *, const char *);
int lie_gguf_metadata(const lie_gguf_catalog *, const char *, lie_gguf_value *);
int lie_gguf_unsigned(const lie_gguf_value *, uint64_t *);
int lie_gguf_float(const lie_gguf_value *, double *);
int lie_gguf_string_equal(const lie_gguf_value *, const char *);
/* Explicit read-only weight mapping; separate from catalog admission. Opening
 * this on original weights requires the coordinated inference window. Owns a
 * duplicate O_NOATIME descriptor, tensor index and mapping, so the catalog may
 * close first. GPU registrations must close before payload_close. No conversion,
 * eager payload read, CPU forward or full-model checksum is performed. */
typedef struct lie_gguf_payload lie_gguf_payload;
lie_status lie_gguf_payload_open(const lie_gguf_catalog *, lie_gguf_payload **, lie_error *);
void lie_gguf_payload_close(lie_gguf_payload **);
lie_status lie_gguf_payload_check_identity(const lie_gguf_payload *, lie_error *);
const void *lie_gguf_payload_data(const lie_gguf_payload *, size_t *bytes);
lie_status lie_gguf_payload_tensor(const lie_gguf_payload *, const char *,
                                 const void **, size_t *, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
