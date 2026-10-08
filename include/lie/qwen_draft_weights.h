/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_DRAFT_WEIGHTS_H
#define LIE_QWEN_DRAFT_WEIGHTS_H
#include "lie/qwen_io_weights.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_qwen_draft_weights lie_qwen_draft_weights;
#define LIE_QWEN_DRAFT_SELECTION_ABI 1u
typedef enum {LIE_QWEN_DRAFT_DEFAULT,LIE_QWEN_DRAFT_PREFIX,LIE_QWEN_DRAFT_IDS,LIE_QWEN_DRAFT_ALL} lie_qwen_draft_selection_kind;
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_qwen_draft_selection_kind kind;
    uint32_t prefix;
    const int64_t *ids;
    size_t count,metadata_budget_bytes;
} lie_qwen_draft_selection;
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
/* Original default / integer prefix / unique file IDs / None selection.
 * Input IDs are copied, filtered to physical vocab and sorted/unique, then
 * gathered as original affine4 rows without requantization. ALL and PREFIX0
 * return OK with no separate catalogue: MTP borrows the existing main head.
 * Limits admit <=1048576 input IDs; negative IDs explicitly refuse. */
lie_status lie_qwen_draft_weights_open_selected(const lie_qwen_io_weights *,const lie_qwen_draft_selection *,lie_qwen_draft_weights **,lie_error *);
lie_status lie_qwen_draft_weights_id(const lie_qwen_draft_weights *,uint32_t,uint32_t *,lie_error *);
/* Immutable HOST map loan; expires only at catalogue close. */
lie_status lie_qwen_draft_weights_map_host(const lie_qwen_draft_weights *,const uint32_t **,uint32_t *,lie_error *);
/* Original full head source, borrowed through this catalogue. The native
 * loader rereads this whole triple before GPU row selection, as Python does. */
const lie_affine4 *lie_qwen_draft_weights_head(const lie_qwen_draft_weights *);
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
