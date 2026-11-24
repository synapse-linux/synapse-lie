/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN4EXP_CONFIG_H
#define LIE_QWEN4EXP_CONFIG_H
#include "lie/executor.h"
#include "lie/model_metadata.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_QWEN4EXP_TRUNK_LAYERS 48u
#define LIE_QWEN4EXP_Q2_LAYERS LIE_QWEN4EXP_TRUNK_LAYERS
#define LIE_QWEN4EXP_PLE_HEAD_LIMIT 128u
#define LIE_QWEN4EXP_PLE_NGRAM_LIMIT 16u

/* Shared value descriptor extracted from LIE's DGX qwen4exp_gguf catalogue.
 * This source contract owns no tensor/file/device handles. The general
 * geometry parser leaves vocabulary zero until weight binding. Down widths
 * describe the selected metadata profile; tensors still require binding.
 * Storage limits below are not a claim that every shape is executable. */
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
    uint64_t ple_rows; /* Logical extent: max(head offset + head vocabulary). */
    uint64_t ple_table_rows; /* Physical table rows, including GGUF padding. */
    uint64_t ple_layer_multipliers[LIE_QWEN4EXP_PLE_NGRAM_LIMIT];
    uint64_t ple_head_offsets[LIE_QWEN4EXP_PLE_HEAD_LIMIT];
    uint64_t ple_head_vocab_sizes[LIE_QWEN4EXP_PLE_HEAD_LIMIT];
    uint32_t full_attention_interval, rope_sections[4], compression_ratio;
    uint32_t ple_present; /* Absent: zero, with ple_layer == UINT32_MAX. */
} lie_qwen4exp_config;

/* C17 geometry admission matching independently pinned Qwen Config::FromGguf.
 * Accepts the existing UD/Q2 geometry, optional PLE, and zero/one nextn layer.
 * It does not qualify weights, tensor formats, memory fit, MTP or inference.
 * Floats retain the pinned parser's F32 rounding, stored in the shared double
 * fields. No allocation/I/O. Failure leaves *out unchanged; error is optional.
 * REQUIRE_TRUNK also requires PLE on a linear layer. PADDED_Q2 enables the
 * already qualified provider's exact DS4 metadata extension: paired 640/768
 * widths and missing RoPE sections only for its pinned source identity. It
 * does not relax malformed or present metadata. No DS4 implementation is used. */
#define LIE_QWEN4EXP_REQUIRE_TRUNK 1u
#define LIE_QWEN4EXP_PADDED_Q2 2u
lie_status lie_qwen4exp_config_read(const lie_model_metadata *, uint32_t flags,
                                  lie_qwen4exp_config *out, lie_error *);
int lie_qwen4exp_config_is_linear(const lie_qwen4exp_config *, uint32_t layer);

#ifdef __cplusplus
}
#endif
#endif
