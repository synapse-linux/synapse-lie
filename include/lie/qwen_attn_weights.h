/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_ATTN_WEIGHTS_H
#define LIE_QWEN_ATTN_WEIGHTS_H
#include "lie/qwen_hc_weights.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_qwen_attn_weights lie_qwen_attn_weights;
typedef struct {
    lie_affine4_layout input_raw,input_frag,output_raw,output_frag;
    size_t q_offset,k_offset,iq_offset,ik_offset,inv_offset,parameter_bytes;
    uint64_t payload_bytes;
} lie_qwen_attn_weight_layout;
/* Metadata-only, whole-layer binding: owns five affine views, borrows the
 * index; close first. Fixed Q24/KV2/D256/indexQ4/K1/D128/rotary64 geometry. */
lie_status lie_qwen_attn_weights_open(const lie_weight_index *,const lie_qwen_mlx_config *,uint32_t layer,lie_qwen_attn_weights **,lie_error *);
/* Explicit attention stem for the original MTP layer or another named layer.
 * The same geometry/shape/byte guards apply; no index or payload is copied. */
lie_status lie_qwen_attn_weights_open_named(const lie_weight_index *,const lie_qwen_mlx_config *,const char *stem,lie_qwen_attn_weights **,lie_error *);
void lie_qwen_attn_weights_close(lie_qwen_attn_weights **);
lie_status lie_qwen_attn_weights_layout(const lie_qwen_attn_weights *,lie_qwen_attn_weight_layout *,lie_error *);
/* Loading owner only: raw MLX bytes, no requantization. input=0 stacks
 * Q/gate | K | V | index Q/K; output=1 reads O projection. Pack separately. */
lie_status lie_qwen_attn_weights_matrix(const lie_qwen_attn_weights *,unsigned output,void *,size_t,lie_error *);
/* Four finite BF16 norm vectors -> F32 scales using explicit SCALE/DELTA
 * convention; 32 RoPE frequencies are pow(theta,-i/32) in F64, rounded F32.
 * Destination is little-endian, may be unaligned. A read/conversion error
 * invalidates its entire contents. Blocking read-only I/O, no model forward. */
lie_status lie_qwen_attn_weights_parameters(const lie_qwen_attn_weights *,lie_qwen_norm_mode,void *,size_t,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
