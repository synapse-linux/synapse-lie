/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN4EXP_GGUF_H
#define LIE_QWEN4EXP_GGUF_H
#include "lie/gguf.h"
#include "lie/qwen_ngram.h"
#include "lie/qwen_mlx.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_QWEN4EXP_Q2_LAYERS 48u
#define LIE_QWEN4EXP_PLE_HEAD_LIMIT 128u
#define LIE_QWEN4EXP_PLE_NGRAM_LIMIT 16u

typedef struct lie_qwen4exp_gguf lie_qwen4exp_gguf;
typedef enum {
    LIE_QWEN4EXP_RECURRENT = 1,
    LIE_QWEN4EXP_QSA_ATTENTION = 2
} lie_qwen4exp_layer_kind;

/* A borrowed descriptor into the pinned GGUF file. SIZE_MAX denotes an
 * optional tensor absent from this model profile. Payload remains encoded. */
typedef struct {
    size_t index;
    const lie_gguf_tensor_info *info;
} lie_qwen4exp_tensor;

typedef struct {
    uint32_t hidden, vocabulary, context_length, stored_layers, trunk_layers, predictor_layers;
    uint32_t experts, experts_used, expert_width, shared_expert_width;
    uint32_t down_logical_width, down_physical_width;
    uint32_t hc_streams, hc_low_rank;
    uint32_t attention_heads, attention_kv_heads;
    uint32_t attention_key_length, attention_value_length, rope_dimension;
    uint32_t ssm_conv_kernel, ssm_state_size, ssm_group_count;
    uint32_t ssm_time_step_rank, ssm_inner_size;
    uint32_t qsa_heads, qsa_key_length, qsa_top_k;
    uint32_t full_attention_layers, recurrent_layers;
    double rms_epsilon, rope_freq_base;
    uint32_t ple_layer, ple_dimension, ple_kernel, ple_ngram_size;
    uint32_t ple_heads_per_ngram, ple_heads, ple_eos;
    uint64_t ple_rows;
    uint64_t ple_layer_multipliers[LIE_QWEN4EXP_PLE_NGRAM_LIMIT];
    uint64_t ple_head_offsets[LIE_QWEN4EXP_PLE_HEAD_LIMIT];
    uint64_t ple_head_vocab_sizes[LIE_QWEN4EXP_PLE_HEAD_LIMIT];
} lie_qwen4exp_config;

typedef struct {
    lie_qwen4exp_tensor attn_norm, attn_down, attn_up, attn_inject;
    lie_qwen4exp_tensor ffn_norm, ffn_down, ffn_up, ffn_inject;
    lie_qwen4exp_tensor router, gate_experts, up_experts, down_experts;
    lie_qwen4exp_tensor shared_router, shared_gate, shared_up, shared_down;
    /* For recurrent layers: qkv, gate, conv, dt, A, beta, alpha, norm, out. */
    lie_qwen4exp_tensor recurrent[9];
    /* For QSA layers: q, k, v, out, q/k norm, index q/k, index q/k norm. */
    lie_qwen4exp_tensor attention[10];
    /* Populated only on the single metadata-declared PLE layer. */
    lie_qwen4exp_tensor ple[6];
    uint32_t kind;
} lie_qwen4exp_layer;

typedef struct {
    lie_qwen4exp_tensor embedding, output;
    lie_qwen4exp_tensor hc_head_norm, hc_head_down, hc_head_up;
    lie_qwen4exp_tensor ple_table;
    uint32_t output_tied;
} lie_qwen4exp_global;

/* Metadata-only binding for the Antirez Q2 GGUF profile. It checks the 48
 * autoregressive layers, keeps dense Q8_0 matrices in their source encoding,
 * preserves routed IQ2_XXS/Q2_K expert bytes and leaves the separate MTP
 * predictor descriptors unbound. The GGUF file is borrowed and must outlive
 * the returned catalogue. No payload, GPU, or forward work. */
lie_status lie_qwen4exp_gguf_q2_open(const lie_gguf_file *,
                                      lie_qwen4exp_gguf **, lie_error *);
/* Map only the validated Qwen4Exp AR state geometry into LIE's shared text
 * state contract. This does not bind MLX weights or claim graph compatibility. */
lie_status lie_qwen4exp_state_config(const lie_qwen4exp_gguf *,
                                      lie_qwen_mlx_config *,lie_error *);
/* Copies the validated PLE n-gram hash geometry into LIE's shared physical-ID
 * planner. This is metadata translation only; it does not read the table. */
lie_status lie_qwen4exp_ngram_options(const lie_qwen4exp_gguf *,
                                      lie_qwen_ngram_options *,lie_error *);
void lie_qwen4exp_gguf_close(lie_qwen4exp_gguf **);
const lie_qwen4exp_config *lie_qwen4exp_gguf_config(const lie_qwen4exp_gguf *);
const lie_qwen4exp_global *lie_qwen4exp_gguf_global(const lie_qwen4exp_gguf *);
const lie_qwen4exp_layer *lie_qwen4exp_gguf_layer(const lie_qwen4exp_gguf *,
                                                   uint32_t layer);
const lie_gguf_file *lie_qwen4exp_gguf_file(const lie_qwen4exp_gguf *);

#ifdef __cplusplus
}
#endif
#endif
