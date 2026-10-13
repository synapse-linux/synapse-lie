/* SPDX-License-Identifier: MIT */
#ifndef LIE_GGUF_H
#define LIE_GGUF_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif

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
const lie_gguf_tensor_info *lie_gguf_tensor_at(const lie_gguf_file *, size_t);
/* Accepts a NUL-terminated name or the exact borrowed name pointer returned by
 * lie_gguf_tensor_at; GGUF names themselves are length-delimited. */
size_t lie_gguf_tensor_find(const lie_gguf_file *, const char *);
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
typedef struct { const char *data;size_t bytes; } lie_gguf_string;
lie_status lie_gguf_metadata_array_strings(const lie_gguf_file *,const char *,
    lie_gguf_string *,size_t,size_t *,lie_error *);

#ifdef __cplusplus
}
#endif
#endif
