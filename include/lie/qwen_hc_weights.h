/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_HC_WEIGHTS_H
#define LIE_QWEN_HC_WEIGHTS_H
#include "lie/qwen_mlx.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef enum { LIE_QWEN_NORM_SCALE=1,LIE_QWEN_NORM_DELTA=2 } lie_qwen_norm_mode;
typedef struct {
    lie_qwen_norm_mode mode;
    uint32_t layers;
    uint64_t payload_bytes;
    double minimum_mean,maximum_mean,median,median_lower,median_upper;
} lie_qwen_norm_convention;
/* Blocking loading-owner calibration over every configured attention HC norm.
 * Requires all BF16 vectors; no default if missing/ambiguous. Maximum 16 MiB
 * payload, bounded stack scratch. Uses the pinned classification thresholds,
 * conservatively refusing when an F32-reduction error interval crosses them.
 * Output unchanged on failure. No model forward or GPU work. */
lie_status lie_qwen_norm_detect(const lie_weight_index *,const lie_qwen_mlx_config *,lie_qwen_norm_convention *,lie_error *);
/* Original reader.py classification of the already-completed F32 GPU means,
 * each promoted to the original HOST double. No CPU weight reduction, error
 * interval or payload read. Count0 returns the original SCALE default; count
 * is bounded by LIE_QWEN_MLX_LAYERS. Classification failure preserves output.
 * payload_bytes reports the norm tensors consumed by the GPU caller. */
lie_status lie_qwen_norm_classify_means(const double *,uint32_t count,uint64_t payload_bytes,
    lie_qwen_norm_convention *,lie_error *);
typedef struct lie_qwen_hc_weights lie_qwen_hc_weights;
typedef struct {
    lie_affine4_layout down_raw,down_frag,up_raw,up_frag;
    size_t scale_bytes;
    uint64_t payload_bytes;
    lie_affine4_layout down_tiled,up_tiled;
} lie_qwen_hc_weight_layout;
/* Metadata-only binding of an explicit HC tensor stem. Borrows the index and
 * owns down/inject/up views. has_inject=0 binds a final mixer. Close before index.
 * Geometry/names come from the caller; no layer/format/convention guessing. */
lie_status lie_qwen_hc_weights_open(const lie_weight_index *,const lie_qwen_mlx_config *,const char *stem,unsigned has_inject,
                                   lie_qwen_hc_weights **,lie_error *);
void lie_qwen_hc_weights_close(lie_qwen_hc_weights **);
lie_status lie_qwen_hc_weights_layout(const lie_qwen_hc_weights *,lie_qwen_hc_weight_layout *,lie_error *);
/* Raw affine4 stack [down | injection] for up=0, or up projection for up=1.
 * Pack separately using lie_affine4_pack; bytes retain checkpoint quantization. */
lie_status lie_qwen_hc_weights_matrix(const lie_qwen_hc_weights *,unsigned up,void *,size_t,lie_error *);
/* Read BF16 scale/delta, validate finite, expand to F32 (add one for DELTA),
 * little-endian bytes. No affine4 dequantization. Destination may be unaligned.
 * Any read/conversion error invalidates the entire destination. */
lie_status lie_qwen_hc_weights_scale(const lie_qwen_hc_weights *,lie_qwen_norm_mode,void *,size_t,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
