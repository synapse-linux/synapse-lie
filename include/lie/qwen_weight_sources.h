/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_WEIGHT_SOURCES_H
#define LIE_QWEN_WEIGHT_SOURCES_H
#include "lie/qwen_mtp_weights.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Metadata-only views of verified bindings. No reads, allocations, conversion
 * or device access. Names/shapes and bindings remain borrowed until catalogue
 * close. Output is unchanged on failure. Consumers preserve the original
 * loading order, rather than deriving it from struct member order. */
typedef struct {
    const lie_affine4 *down,*inject,*up;
    lie_weight_component norm;
} lie_qwen_hc_sources;
typedef struct {
    const lie_affine4 *matrix[5]; /* QKV/Z/b/a/out or Q/gate,K,V,indexQK,out. */
    lie_weight_component parameter[4]; /* GDN conv,A_log,dt_bias,norm; attention q,k,iq,ik. */
    double rope_theta; /* Attention only; GDN zero. */
    uint32_t key_rows,value_rows,conv_rows,conv_kernel; /* GDN channels; attention zero. */
} lie_qwen_branch_sources;
typedef struct {
    const lie_affine4 *routed[3],*shared[3],*shared_gate;
    lie_weight_component router;
    uint32_t routed_experts;
} lie_qwen_moe_sources;
typedef struct {
    const lie_affine4 *key,*value;
    lie_weight_component parameter[4],constant[3]; /* key/query/conv norms,conv; hash constants. */
    lie_weight_component table_scale; /* Optional scalar; info==NULL means 1.0. */
} lie_qwen_ple_sources;
typedef struct {
    const lie_affine4 *fc[2];
    lie_weight_component norm[2]; /* Both norms precede both FCs in original load. */
} lie_qwen_mtp_sources;
lie_status lie_qwen_hc_weights_sources(const lie_qwen_hc_weights *,lie_qwen_hc_sources *,lie_error *);
lie_status lie_qwen_gdn_weights_sources(const lie_qwen_gdn_weights *,lie_qwen_branch_sources *,lie_error *);
lie_status lie_qwen_attn_weights_sources(const lie_qwen_attn_weights *,lie_qwen_branch_sources *,lie_error *);
lie_status lie_qwen_moe_weights_sources(const lie_qwen_moe_weights *,lie_qwen_moe_sources *,lie_error *);
lie_status lie_qwen_ple_weights_sources(const lie_qwen_ple_weights *,lie_qwen_ple_sources *,lie_error *);
lie_status lie_qwen_mtp_weights_sources(const lie_qwen_mtp_weights *,lie_qwen_mtp_sources *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
