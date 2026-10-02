/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_GDN_WEIGHTS_H
#define LIE_QWEN_GDN_WEIGHTS_H
#include "lie/qwen_mlx.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_qwen_gdn_weights lie_qwen_gdn_weights;
typedef struct {
    lie_affine4_layout input_raw,input_frag,output_raw,output_frag;
    size_t conv_offset,a_log_offset,dt_bias_offset,norm_offset,parameter_bytes;
    uint64_t payload_bytes;
} lie_qwen_gdn_weight_layout;
/* Metadata-only binding, borrowing the index. Owns five affine matrix views;
 * close before the index. This selects a complete layer, not a TP shard. */
lie_status lie_qwen_gdn_weights_open(const lie_weight_index *,const lie_qwen_mlx_config *,uint32_t layer,
                                    lie_qwen_gdn_weights **,lie_error *);
void lie_qwen_gdn_weights_close(lie_qwen_gdn_weights **);
lie_status lie_qwen_gdn_weights_layout(const lie_qwen_gdn_weights *,lie_qwen_gdn_weight_layout *,lie_error *);
/* Blocking read-only staging for the loading/I/O owner, never the HTTP loop.
 * input=0: QKV/Z/b/a row stack; output=1: out_proj. Raw MLX affine4 bytes are
 * packed separately with lie_affine4_pack. No dequantization/requantization. */
lie_status lie_qwen_gdn_weights_matrix(const lie_qwen_gdn_weights *,unsigned output,void *,size_t,lie_error *);
/* Conv and norm remain BF16. A_log/dt_bias expand BF16 bits to F32 exactly;
 * all offsets are 16-byte aligned, bytes little-endian. No model arithmetic.
 * Any read error invalidates the entire staging output. */
lie_status lie_qwen_gdn_weights_parameters(const lie_qwen_gdn_weights *,void *,size_t,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
