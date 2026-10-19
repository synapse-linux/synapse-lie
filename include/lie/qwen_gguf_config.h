/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_GGUF_CONFIG_H
#define LIE_QWEN_GGUF_CONFIG_H
#include "lie/gguf_reader.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_QWEN_GGUF_MAX_PLE_HEADS 16u
#define LIE_QWEN_GGUF_MAX_PLE_NGRAM 3u
/* Original qwen4exp GGUF metadata and admitted kernel profile, not MLX/Spark.
 */
typedef struct {
  uint32_t num_layers;
  uint32_t num_layers_all;
  uint32_t hidden_size;
  uint32_t vocab_size;
  uint32_t context_length;
  float rms_eps;
  uint32_t hc_count;
  uint32_t hc_low_rank;
  uint32_t full_attention_interval;
  uint32_t num_heads;
  uint32_t num_kv_heads;
  uint32_t head_dim;
  uint32_t rotary_dim;
  float rope_theta;
  uint32_t rope_sections[4];
  uint32_t indexer_heads;
  uint32_t indexer_head_dim;
  uint32_t indexer_top_k;
  uint32_t compress_ratio;
  uint32_t ssm_conv_kernel;
  uint32_t ssm_head_dim;
  uint32_t ssm_num_k_heads;
  uint32_t ssm_num_v_heads;
  uint32_t ssm_inner_size;
  uint32_t num_experts;
  uint32_t num_experts_used;
  uint32_t expert_ff;
  uint32_t expert_down_input;
  uint32_t shared_expert_ff;
  int32_t ple_layer;
  uint32_t ple_ngram_size;
  uint32_t ple_heads_per_ngram;
  uint32_t ple_heads;
  uint32_t ple_head_dim;
  uint32_t ple_conv_kernel;
  uint32_t ple_eos_token;
  uint64_t ple_multipliers[3];
  uint32_t ple_head_offsets[16];
  uint32_t ple_head_vocab[16];
  uint64_t ple_rows;
  uint32_t nextn_layers;
} lie_qwen_gguf_config;
/* Metadata-only; output untouched on refusal. No allocation/payload/device I/O.
 */
lie_status lie_qwen_gguf_config_read(const lie_gguf_reader *,
                                     bool require_trunk, lie_qwen_gguf_config *,
                                     lie_error *);
bool lie_qwen_gguf_config_mtp_matches(const lie_qwen_gguf_config *,
                                      const lie_qwen_gguf_config *);
uint32_t lie_qwen_gguf_config_hc_dim(const lie_qwen_gguf_config *);
uint32_t lie_qwen_gguf_config_ssm_key_dim(const lie_qwen_gguf_config *);
uint32_t lie_qwen_gguf_config_ssm_value_dim(const lie_qwen_gguf_config *);
bool lie_qwen_gguf_config_is_linear(const lie_qwen_gguf_config *, uint32_t);
#ifdef __cplusplus
}
#endif
#endif
