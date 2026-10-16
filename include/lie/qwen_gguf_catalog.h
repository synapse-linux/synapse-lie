/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_GGUF_CATALOG_H
#define LIE_QWEN_GGUF_CATALOG_H
#include "lie/qwen_gguf_config.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed original GGUF tensor binding. No requantization or payload read. */
typedef struct {
  const void *data;
  uint32_t type;
  uint64_t cols, rows, experts, file_offset;
  uint32_t shard;
  lie_gguf_string name;
} lie_qwen_gguf_tensor;
typedef struct {
  lie_qwen_gguf_tensor norm, down, up, inject;
} lie_qwen_gguf_mixer;
typedef struct {
  bool linear;
  lie_qwen_gguf_mixer hc_attn;
  lie_qwen_gguf_mixer hc_ffn;
  lie_qwen_gguf_tensor ssm_qkv;
  lie_qwen_gguf_tensor ssm_gate;
  lie_qwen_gguf_tensor ssm_conv1d;
  lie_qwen_gguf_tensor ssm_alpha;
  lie_qwen_gguf_tensor ssm_beta;
  lie_qwen_gguf_tensor ssm_dt;
  lie_qwen_gguf_tensor ssm_a;
  lie_qwen_gguf_tensor ssm_norm;
  lie_qwen_gguf_tensor ssm_out;
  lie_qwen_gguf_tensor attn_q;
  lie_qwen_gguf_tensor attn_k;
  lie_qwen_gguf_tensor attn_v;
  lie_qwen_gguf_tensor attn_out;
  lie_qwen_gguf_tensor attn_q_norm;
  lie_qwen_gguf_tensor attn_k_norm;
  lie_qwen_gguf_tensor indexer_q;
  lie_qwen_gguf_tensor indexer_k;
  lie_qwen_gguf_tensor indexer_q_norm;
  lie_qwen_gguf_tensor indexer_k_norm;
  lie_qwen_gguf_tensor ple_key;
  lie_qwen_gguf_tensor ple_value;
  lie_qwen_gguf_tensor ple_norm_key;
  lie_qwen_gguf_tensor ple_norm_query;
  lie_qwen_gguf_tensor ple_norm_conv;
  lie_qwen_gguf_tensor ple_conv1d;
  lie_qwen_gguf_tensor router;
  lie_qwen_gguf_tensor ffn_gate_exps;
  lie_qwen_gguf_tensor ffn_up_exps;
  lie_qwen_gguf_tensor ffn_down_exps;
  lie_qwen_gguf_tensor shexp_gate_inp;
  lie_qwen_gguf_tensor shexp_gate;
  lie_qwen_gguf_tensor shexp_up;
  lie_qwen_gguf_tensor shexp_down;
  lie_qwen_gguf_tensor nextn_enorm;
  lie_qwen_gguf_tensor nextn_hnorm;
  lie_qwen_gguf_tensor nextn_eh_proj;
  lie_qwen_gguf_mixer nextn_head;
} lie_qwen_gguf_layer;
typedef struct lie_qwen_gguf_catalog lie_qwen_gguf_catalog;
typedef struct {
  lie_qwen_gguf_config config;
  lie_qwen_gguf_tensor token_embd, output, ple_table;
  lie_qwen_gguf_mixer hc_head;
  size_t layers;
  bool mtp;
} lie_qwen_gguf_catalog_info;
/* C17 owns the catalogue/records; source mappings are borrowed through every
 * consumer. Retire consumers before closing source. Catalogue close reads no
 * borrowed bytes and may follow checked source retirement. Any non-null failed
 * output must be closed. Trunk=NULL binds trunk; otherwise bind the MTP sidecar
 * against exact pre-growth trunk constants/vocabulary. No device operations. */
lie_status lie_qwen_gguf_catalog_bind(const lie_gguf_reader *,
                                      const lie_qwen_gguf_config *trunk,
                                      lie_qwen_gguf_catalog **, lie_error *);
void lie_qwen_gguf_catalog_close(lie_qwen_gguf_catalog **);
const lie_qwen_gguf_catalog_info *
lie_qwen_gguf_catalog_info_get(const lie_qwen_gguf_catalog *);
const lie_qwen_gguf_layer *
lie_qwen_gguf_catalog_layer(const lie_qwen_gguf_catalog *, size_t);
size_t lie_qwen_gguf_catalog_owned_bytes(const lie_qwen_gguf_catalog *);
/* Exclusive cold-loader mirror of the original max(checkpoint, requested)
 * context growth after predictor binding. It changes no source/checkpoint or
 * arithmetic constants and must precede device upload/consumer publication. */
void lie_qwen_gguf_catalog_grow_context(lie_qwen_gguf_catalog *, uint32_t);
size_t lie_qwen_gguf_tensor_row_bytes(uint32_t, uint64_t);
#ifdef __cplusplus
}
#endif
#endif
