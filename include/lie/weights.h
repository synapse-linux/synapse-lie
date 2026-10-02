/* SPDX-License-Identifier: MIT */
#ifndef LIE_WEIGHTS_H
#define LIE_WEIGHTS_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Bounded, read-only Safetensors shards. No model graph or device dependency.
 * Open reads metadata only. Reads use an owned FD, never the current path target.
 * Callers keep the shard alive through all reads/bindings; close is exclusive.
 * Concurrent pread calls are allowed. A failed read invalidates its output.
 * Stat checks detect ordinary mutation, not hostile writes or content identity. */
#define LIE_WEIGHT_HEADER_LIMIT (4u * 1024u * 1024u)
#define LIE_WEIGHT_TENSOR_LIMIT 16384u
#define LIE_WEIGHT_NAME_LIMIT 511u
#define LIE_WEIGHT_RANK_LIMIT 8u
typedef struct lie_weight_file lie_weight_file;
typedef enum {
    LIE_WEIGHT_BOOL=1, LIE_WEIGHT_U8, LIE_WEIGHT_I8, LIE_WEIGHT_U16,
    LIE_WEIGHT_I16, LIE_WEIGHT_F16, LIE_WEIGHT_BF16, LIE_WEIGHT_U32,
    LIE_WEIGHT_I32, LIE_WEIGHT_F32, LIE_WEIGHT_U64, LIE_WEIGHT_I64,
    LIE_WEIGHT_F64
} lie_weight_dtype;
typedef struct {
    const char *name; /* Borrowed until file close. */
    lie_weight_dtype dtype;
    uint32_t rank;
    uint64_t shape[LIE_WEIGHT_RANK_LIMIT], bytes;
} lie_weight_info;
lie_status lie_weight_open(const char *, lie_weight_file **, lie_error *);
void lie_weight_close(lie_weight_file **);
size_t lie_weight_count(const lie_weight_file *);
const lie_weight_info *lie_weight_at(const lie_weight_file *, size_t);
/* SIZE_MAX means absent. Indices remain stable until close. */
size_t lie_weight_find(const lie_weight_file *, const char *);
lie_status lie_weight_read(const lie_weight_file *, size_t index, uint64_t offset,
                           void *out, size_t bytes, lie_error *);

/* MLX affine4/group32: U32[N,K/8], BF16[N,K/32] scales and biases.
 * Bind can reference three different shards; it reads no tensor payload.
 * Host staging is byte-exact little-endian; it never dequantizes/requantizes.
 * These are blocking I/O primitives for a future bounded reactive I/O owner,
 * not calls to place on the HTTP loop or a running device owner. */
typedef struct lie_affine4 lie_affine4;
lie_status lie_affine4_bind(lie_weight_file *words, size_t wi,
                           lie_weight_file *scales, size_t si,
                           lie_weight_file *biases, size_t bi,
                           lie_affine4 **out, lie_error *);
void lie_affine4_close(lie_affine4 **);
uint32_t lie_affine4_rows(const lie_affine4 *);
uint32_t lie_affine4_columns(const lie_affine4 *);
typedef struct {
    uint32_t rows, columns, padded_rows;
    size_t words_bytes, scales_offset, biases_offset, bytes;
} lie_affine4_layout;
/* frag=0: checkpoint row-major staging; frag=1: TensorFold fragment layout,
 * words [ceil(N/128)*2][K/32][8][32], scales/biases [K/32][ceil(N/128)*128].
 * Shape/layout only: no allocation, no CUDA launch and no performance claim. */
lie_status lie_affine4_plan(uint32_t rows, uint32_t columns, int frag,
                           lie_affine4_layout *, lie_error *);
lie_status lie_affine4_read_rows(const lie_affine4 *, uint32_t first, uint32_t count,
                                void *out, size_t bytes, lie_error *);
/* Caller owns non-overlapping buffers. Buffers may be unaligned. Invalid
 * dimensions/capacity/overlap are rejected before writing any destination. */
lie_status lie_affine4_pack(uint32_t rows, uint32_t columns,
                           const void *src, size_t src_bytes,
                           void *dst, size_t dst_bytes, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
