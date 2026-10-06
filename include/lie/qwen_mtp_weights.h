/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_MTP_WEIGHTS_H
#define LIE_QWEN_MTP_WEIGHTS_H
#include "lie/qwen_model_weights.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    lie_affine4_layout fc_raw[2],fc_frag[2]; /* embedding, hidden */
    size_t norm_bytes[2];
    const lie_qwen_layer_weights *layer;
    const lie_qwen_hc_weights *mixer;
    lie_qwen_hc_weight_layout mixer_layout;
    lie_qwen_model_weight_group group;
} lie_qwen_mtp_weight_view;
/* Complete original MLX MTPW binding: two norms/FCs, attention + MoE + both
 * inject HC branches, and the final non-inject mixer. Main embedding/head are
 * borrowed by execution from the model's global weights. Metadata-only bind;
 * no CPU forward, payload read, requantization or GPU work. Close before index.
 * Supports the pinned one-layer affine4 MTP checkpoint; missing weights refuse. */
lie_status lie_qwen_mtp_weights_open(const lie_weight_index *,const lie_qwen_mlx_config *,lie_qwen_mtp_weights **,lie_error *);
void lie_qwen_mtp_weights_close(lie_qwen_mtp_weights **);
lie_status lie_qwen_mtp_weights_view(const lie_qwen_mtp_weights *,lie_qwen_mtp_weight_view *,lie_error *);
/* Blocking loading-owner reads; caller supplies bounded staging. FC0/FC1
 * return unchanged checkpoint affine4 bytes. Norm0/Norm1 return little-endian
 * F32 scales using the already-verified original SCALE/DELTA convention.
 * Failure invalidates staging contents, and preserves binding ownership. */
lie_status lie_qwen_mtp_weights_matrix(const lie_qwen_mtp_weights *,unsigned,void *,size_t,lie_error *);
lie_status lie_qwen_mtp_weights_norm(const lie_qwen_mtp_weights *,unsigned,lie_qwen_norm_mode,void *,size_t,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
