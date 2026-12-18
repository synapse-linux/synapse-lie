/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN4EXP_GGUF_H
#define LIE_QWEN4EXP_GGUF_H
#include "lie/gguf.h"
#include "lie/qwen4exp_config.h"
#include "lie/qwen_ngram.h"
#include "lie/qwen_mlx.h"
#ifdef __cplusplus
extern "C" {
#endif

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
/* Pre-device metadata admission for the same profile. It checks the pinned
 * GGUF owner before and after reading metadata, does not bind tensors or read
 * payload, and leaves *out unchanged on failure. */
lie_status lie_qwen4exp_gguf_q2_config_read(const lie_gguf_file *,
                                             lie_qwen4exp_config *, lie_error *);
/* Q4 geometry admission is deliberately separate from the Q2 profile. This
 * metadata-only API establishes the model geometry only; it does not bind
 * routed tensor types, weights, a provider, or an executable runtime. */
lie_status lie_qwen4exp_gguf_q4_config_read(const lie_gguf_file *,
                                             lie_qwen4exp_config *, lie_error *);
lie_status lie_qwen4exp_gguf_q2_open(const lie_gguf_file *,
                                      lie_qwen4exp_gguf **, lie_error *);
/* Antirez Q4 trunk catalogue. Validates encoded descriptors before any
 * device bindings. The caller retains the GGUF file for the catalogue lifetime. */
lie_status lie_qwen4exp_gguf_q4_open(const lie_gguf_file *,
                                    lie_qwen4exp_gguf **, lie_error *);
/* Select the original Q2 or Q4 trunk by its first routed gate descriptor.
 * Validate the entire selected catalogue before publishing the borrowed view. */
lie_status lie_qwen4exp_gguf_open(const lie_gguf_file *,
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
