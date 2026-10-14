/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_IO_WEIGHTS_H
#define LIE_QWEN_IO_WEIGHTS_H
#include "lie/qwen_mlx.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_qwen_io_weights lie_qwen_io_weights;
typedef struct { lie_affine4_layout embedding_raw,head_raw,head_frag;uint64_t payload_bytes; } lie_qwen_io_weight_layout;
/* Metadata-only binding of independent language_model.model.embed_tokens and
 * language_model.lm_head affine4/group32 matrices. No implicit weight tying,
 * missing-head fallback or requantization. Borrows index; close before index.
 * The final HC mixer uses the separate qwen_hc_weights binding, has_inject=0. */
lie_status lie_qwen_io_weights_open(const lie_weight_index *,const lie_qwen_mlx_config *,lie_qwen_io_weights **,lie_error *);
void lie_qwen_io_weights_close(lie_qwen_io_weights **);
lie_status lie_qwen_io_weights_layout(const lie_qwen_io_weights *,lie_qwen_io_weight_layout *,lie_error *);
/* Loading-owner raw contiguous rows, head=0 embedding/head=1 output matrix.
 * Caller packs head separately. Errors invalidate the whole destination. */
lie_status lie_qwen_io_weights_read(const lie_qwen_io_weights *,unsigned head,uint32_t first,uint32_t count,void *,size_t,lie_error *);
/* Immutable metadata loan for exact sparse draft-head selection. No payload
 * read or new owner; valid until IO close, never close this loan individually. */
const lie_affine4 *lie_qwen_io_weights_head(const lie_qwen_io_weights *);
/* Same immutable loan for original direct embedding upload; no payload read. */
const lie_affine4 *lie_qwen_io_weights_embedding(const lie_qwen_io_weights *);
#ifdef __cplusplus
}
#endif
#endif
