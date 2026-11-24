/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_CATALOG_INTERNAL_H
#define LIE_DEEPSEEK41_CATALOG_INTERNAL_H

/* Fixed tensors used by the language stack. Routed tensor payloads and the
 * two disk-backed Engram tables are owned separately. */
#define LIE_DEEPSEEK41_FIXED_LAYER_FIELDS(F) \
    F(hc_attn_fn) F(hc_attn_scale) F(hc_attn_base) F(attn_norm) \
    F(attn_q_a) F(attn_q_a_norm) F(attn_q_b) F(attn_kv) F(attn_kv_a_norm) \
    F(attn_sinks) F(attn_output_a) F(attn_output_b) F(attn_compressor_kv) \
    F(attn_compressor_norm) F(attn_compressor_gate) F(indexer_attn_k) \
    F(indexer_k_norm) F(indexer_attn_q_b) F(indexer_proj) F(engram_kv) \
    F(engram_q_norm) F(engram_k_norm) F(hc_ffn_fn) F(hc_ffn_scale) \
    F(hc_ffn_base) F(ffn_norm) F(ffn_gate_inp) F(ffn_exp_probs_b) \
    F(ffn_exp_probs_vl) F(ffn_gate_shexp) F(ffn_up_shexp) F(ffn_down_shexp)

#define LIE_DEEPSEEK41_FIXED_GLOBAL_FIELDS(F) F(token_embedding) F(output_norm) F(output)
#endif
