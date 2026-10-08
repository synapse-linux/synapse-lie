/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_PLE_WEIGHTS_H
#define LIE_QWEN_PLE_WEIGHTS_H
#include "lie/qwen_ngram.h"
#include "lie/qwen_hc_weights.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_qwen_ple_weights lie_qwen_ple_weights;
typedef enum {LIE_QWEN_PLE_AFFINE4=0,LIE_QWEN_PLE_BF16=1,LIE_QWEN_PLE_FP8=2,LIE_QWEN_PLE_NVFP4=3} lie_qwen_ple_table_kind;
typedef struct {
    lie_affine4_layout key_raw,key_frag,value_raw,value_frag;
    size_t query_norm_offset,conv_norm_offset,conv_offset,parameter_bytes;
    uint64_t payload_bytes,metadata_bytes,table_rows,table_bytes;
} lie_qwen_ple_weight_layout;
/* Metadata-only binding of an explicit ordinal in config.ple_layers. Borrows
 * index; owns affine projection/table views and immutable derived n-gram plan.
 * Close before index. No eager n-gram payload load and no table mmap. */
lie_status lie_qwen_ple_weights_open(const lie_weight_index *,const lie_qwen_mlx_config *,uint32_t ordinal,lie_qwen_ple_weights **,lie_error *);
void lie_qwen_ple_weights_close(lie_qwen_ple_weights **);
lie_status lie_qwen_ple_weights_layout(const lie_qwen_ple_weights *,lie_qwen_ple_weight_layout *,lie_error *);
const lie_qwen_ngram *lie_qwen_ple_weights_ngram(const lie_qwen_ple_weights *);
/* GPU staging representation: 4 (MLX affine group32), 16 (BF16), or zero
 * for a missing binding. FP8/NVFP4 rows convert to BF16 in the mapped host
 * pipeline; table_kind names their physical checkpoint representation. */
uint32_t lie_qwen_ple_weights_table_bits(const lie_qwen_ple_weights *);
lie_qwen_ple_table_kind lie_qwen_ple_weights_table_kind(const lie_qwen_ple_weights *);
/* Exclusive loading-owner check of all shipped I64 hash constants. Must pass
 * before gather; failure revokes previous verification. Reads <=7232 bytes.
 * No GPU work or CPU numerical forward. */
lie_status lie_qwen_ple_weights_check(lie_qwen_ple_weights *,lie_error *);
/* Original GPU -> CPU hash check can supply already-retired I64 byte views.
 * Exact lengths and values are checked; no second payload read is performed.
 * Exclusive cold-loading owner only; failure revokes checked state. File
 * metadata is rechecked before publication. Views are borrowed for this call. */
typedef struct {const void *data[3];size_t bytes[3];} lie_qwen_ple_constant_views;
lie_status lie_qwen_ple_weights_check_views(lie_qwen_ple_weights *,const lie_qwen_ple_constant_views *,lie_error *);
uint32_t lie_qwen_ple_weights_checked(const lie_qwen_ple_weights *);
/* Exclusive cold-loader invalidation before an original GPU check starts. */
void lie_qwen_ple_weights_uncheck(lie_qwen_ple_weights *);
lie_status lie_qwen_ple_weights_matrix(const lie_qwen_ple_weights *,unsigned value,void *,size_t,lie_error *);
/* F32 key/query/conv normalization followed by raw BF16 conv[streams*dims,taps].
 * Explicit SCALE/DELTA conversion; little endian, unaligned host destination.
 * Destination invalid on any read/conversion failure. */
lie_status lie_qwen_ple_weights_parameters(const lie_qwen_ple_weights *,lie_qwen_norm_mode,void *,size_t,lie_error *);
/* Legacy staging-loader scalar metadata read; converts the one checkpoint
 * element to F32 before publication. Missing scale is exactly 1. Native cold
 * loading uses the source view and original GPU cast -> HOST scalar sequence. */
lie_status lie_qwen_ple_weights_scale(const lie_qwen_ple_weights *,float *,lie_error *);
/* Count is the number of selected head rows (tokens * ngram heads), not tokens.
 * Output raw triplet [count,head_dim] for affine4, or contiguous BF16 rows
 * for bits=16 (words_bytes=bytes and scales_offset=biases_offset=bytes).
 * The layout carrier describes bytes only; non-affine tables require the mapped host
 * pipeline for gathering, including when SSD was requested. The legacy
 * pread gather APIs below explicitly refuse non-affine tables. Workspace includes mapping/sort/read
 * staging. Read-only sparse I/O, deterministic duplicate scatter/coalescing,
 * no thread creation/allocation/cache. Invoke from a bounded I/O owner, never
 * HTTP or a running device owner. Bindings/index survive through completion. */
lie_status lie_qwen_ple_weights_gather_layout(const lie_qwen_ple_weights *,uint32_t count,lie_affine4_layout *,size_t *,lie_error *);
lie_status lie_qwen_ple_weights_gather(const lie_qwen_ple_weights *,const uint64_t *ids,uint32_t count,
                                      void *,size_t,void *,size_t,lie_affine4_gather_stats *,lie_error *);
lie_status lie_qwen_ple_weights_gather_with_io(const lie_qwen_ple_weights *,const uint64_t *,uint32_t,
                                             void *,size_t,void *,size_t,lie_affine4_gather_stats *,const lie_io_batch *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
