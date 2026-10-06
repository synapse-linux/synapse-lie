/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_DRAFT_WEIGHTS_H
#define LIE_QWEN_DRAFT_WEIGHTS_H
#include "lie/qwen_io_weights.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_qwen_draft_weights lie_qwen_draft_weights;
typedef struct {
    lie_affine4_layout raw,fragment;
    size_t scratch_bytes,staging_bytes,ids_bytes,metadata_bytes;
} lie_qwen_draft_weight_view;
/* Exact pinned default draft vocabulary, sorted/unique and clipped to vocab.
 * Metadata only. Invalid vocab (zero or >1048576) has count zero. */
uint32_t lie_qwen_draft_default_count(uint32_t vocab);
lie_status lie_qwen_draft_default_id(uint32_t vocab,uint32_t ordinal,uint32_t *,lie_error *);
/* Borrows independent full lm_head through the IO owner. Default selection
 * only; no prefix approximation, weight tying, dequantization or payload read.
 * Close before the IO owner/index; returned rows remain original affine4 bytes.
 * metadata_bytes accounts all allocations owned by this new catalogue. */
lie_status lie_qwen_draft_weights_open(const lie_qwen_io_weights *,lie_qwen_draft_weights **,lie_error *);
void lie_qwen_draft_weights_close(lie_qwen_draft_weights **);
lie_status lie_qwen_draft_weights_view(const lie_qwen_draft_weights *,lie_qwen_draft_weight_view *,lie_error *);
/* Blocking loading-owner gather. Caller supplies disjoint output/aligned8
 * scratch; no allocation. Any read failure invalidates output and scratch.
 * ID map is little-endian I64 in exactly the same selected-row order. */
lie_status lie_qwen_draft_weights_read(const lie_qwen_draft_weights *,void *,size_t,void *,size_t,lie_error *);
lie_status lie_qwen_draft_weights_ids(const lie_qwen_draft_weights *,void *,size_t,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
