/* SPDX-License-Identifier: MIT */
#ifndef LIE_GGUF_H
#define LIE_GGUF_H
#include "lie/executor.h"
#include "lie/gguf_string.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Immutable, bounded GGUFv3 catalog. No tensor payload reads, mmap, GPU
 * registration, conversion or full-model hash. Returned views are borrowed
 * until close. Metadata-only catalogs with zero tensors are valid, including
 * the first split shard; they cannot open a tensor payload mapping. Catalog
 * admission alone does not establish a complete executable model.
 * No global state; independent catalogs may be read concurrently. */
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
/* Checked close retains a failed owner. File open can return a partial catalog
 * on error; close every non-null output before releasing its parent. */
lie_status lie_gguf_catalog_close_checked(lie_gguf_catalog **,lie_error *);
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
/* Unregister GPU consumers first. Failed unmap/descriptor retirement retains
 * the payload; retry never reopens/remaps. Open can return a partial payload. */
lie_status lie_gguf_payload_close_checked(lie_gguf_payload **,lie_error *);
lie_status lie_gguf_payload_check_identity(const lie_gguf_payload *, lie_error *);
const void *lie_gguf_payload_data(const lie_gguf_payload *, size_t *bytes);
lie_status lie_gguf_payload_tensor(const lie_gguf_payload *, const char *,
                                 const void **, size_t *, lie_error *);

#define LIE_GGUF_HEADER_LIMIT (32u * 1024u * 1024u)
#define LIE_GGUF_TENSOR_LIMIT 8192u
#define LIE_GGUF_METADATA_LIMIT 8192u
#define LIE_GGUF_RANK_LIMIT 4u

typedef struct lie_gguf_file lie_gguf_file;
typedef enum {
    LIE_GGUF_UINT8=0, LIE_GGUF_INT8=1, LIE_GGUF_UINT16=2,
    LIE_GGUF_INT16=3, LIE_GGUF_UINT32=4, LIE_GGUF_INT32=5,
    LIE_GGUF_FLOAT32=6, LIE_GGUF_BOOL=7, LIE_GGUF_STRING=8,
    LIE_GGUF_ARRAY=9, LIE_GGUF_UINT64=10, LIE_GGUF_INT64=11,
    LIE_GGUF_FLOAT64=12
} lie_gguf_value_type;

typedef enum {
    LIE_GGUF_F32=0, LIE_GGUF_F16=1, LIE_GGUF_Q4_0=2,
    LIE_GGUF_Q4_1=3, LIE_GGUF_Q5_0=6, LIE_GGUF_Q5_1=7,
    LIE_GGUF_Q8_0=8, LIE_GGUF_Q8_1=9, LIE_GGUF_Q2_K=10,
    LIE_GGUF_Q3_K=11, LIE_GGUF_Q4_K=12, LIE_GGUF_Q5_K=13,
    LIE_GGUF_Q6_K=14, LIE_GGUF_Q8_K=15, LIE_GGUF_IQ2_XXS=16,
    LIE_GGUF_IQ2_XS=17, LIE_GGUF_IQ3_XXS=18, LIE_GGUF_IQ1_S=19,
    LIE_GGUF_IQ4_NL=20, LIE_GGUF_IQ3_S=21, LIE_GGUF_IQ2_S=22,
    LIE_GGUF_IQ4_XS=23, LIE_GGUF_I8=24, LIE_GGUF_I16=25,
    LIE_GGUF_I32=26, LIE_GGUF_I64=27, LIE_GGUF_F64=28,
    LIE_GGUF_IQ1_M=29, LIE_GGUF_BF16=30, LIE_GGUF_TQ1_0=34,
    LIE_GGUF_TQ2_0=35, LIE_GGUF_MXFP4=39
} lie_gguf_tensor_type;

typedef struct {
    const char *name; /* Borrowed, length-delimited, valid until close. */
    size_t name_bytes;
    uint32_t type, rank;
    uint64_t dimensions[LIE_GGUF_RANK_LIMIT]; /* GGUF order; dimension 0 is contiguous. */
    uint64_t data_offset, data_bytes; /* Absolute offset and encoded size. */
} lie_gguf_tensor_info;

typedef struct {
    uint32_t version, alignment;
    uint64_t file_bytes, header_bytes, tensor_count, metadata_count;
    uint64_t encoded_tensor_bytes;
} lie_gguf_stats;

/* Read-only metadata/header parse. Payload bytes are not read or mapped. The
 * owned FD pins the original inode; tensors and metadata borrow the file. */
lie_status lie_gguf_open(const char *, lie_gguf_file **, lie_error *);
void lie_gguf_close(lie_gguf_file **);
lie_status lie_gguf_file_check(const lie_gguf_file *, lie_error *);
/* Borrowed read-only descriptor for complete SSD identity hashing. Its inode
 * remains pinned until lie_gguf_close; callers must not seek, write or close. */
int lie_gguf_file_fd(const lie_gguf_file *);
lie_status lie_gguf_file_stats(const lie_gguf_file *, lie_gguf_stats *, lie_error *);
size_t lie_gguf_tensor_count(const lie_gguf_file *);
const lie_gguf_tensor_info *lie_gguf_file_tensor_at(const lie_gguf_file *, size_t);
/* Accepts a NUL-terminated name or the exact borrowed name pointer returned by
 * lie_gguf_file_tensor_at; GGUF names themselves are length-delimited. */
size_t lie_gguf_file_tensor_find(const lie_gguf_file *, const char *);
lie_status lie_gguf_tensor_read(const lie_gguf_file *, size_t tensor,
                                uint64_t offset, void *out, size_t bytes,
                                lie_error *);
/* Encoded block geometry. Unknown GGML tensor types are refused explicitly. */
lie_status lie_gguf_type_geometry(uint32_t type, uint32_t *elements,
                                  uint32_t *bytes, lie_error *);

size_t lie_gguf_metadata_count(const lie_gguf_file *);
size_t lie_gguf_metadata_find(const lie_gguf_file *, const char *);
lie_status lie_gguf_metadata_type(const lie_gguf_file *, size_t,
                                  uint32_t *type, uint32_t *array_type,
                                  uint64_t *array_count, lie_error *);
lie_status lie_gguf_metadata_u64(const lie_gguf_file *, const char *,
                                 uint64_t *, lie_error *);
lie_status lie_gguf_metadata_f64(const lie_gguf_file *, const char *,
                                 double *, lie_error *);
lie_status lie_gguf_metadata_bool(const lie_gguf_file *, const char *,
                                  uint32_t *, lie_error *);
lie_status lie_gguf_metadata_string(const lie_gguf_file *, const char *,
                                    const char **value, size_t *bytes,
                                    lie_error *);
lie_status lie_gguf_metadata_array_u32(const lie_gguf_file *, const char *,
                                        uint32_t *out, size_t capacity,
                                        size_t *count, lie_error *);
lie_status lie_gguf_metadata_array_u64(const lie_gguf_file *, const char *,
                                        uint64_t *out, size_t capacity,
                                        size_t *count, lie_error *);
lie_status lie_gguf_metadata_array_string(const lie_gguf_file *, const char *,
                                          size_t element, const char **value,
                                          size_t *bytes, lie_error *);

/* One linear pass over an immutable string array. Views borrow the GGUF
 * header until close; no tensor payload or per-element prefix rescanning. */
lie_status lie_gguf_metadata_array_strings(const lie_gguf_file *,const char *,
    lie_gguf_string *,size_t,size_t *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
