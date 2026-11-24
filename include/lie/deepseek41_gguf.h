/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_GGUF_H
#define LIE_DEEPSEEK41_GGUF_H
#include "lie/deepseek41_config.h"
#include "lie/gguf.h"
#define LIE_DEEPSEEK41_GGUF_ABI 1u
#ifdef __cplusplus
extern "C" {
#endif

typedef struct { size_t index; const lie_gguf_tensor_info *info; } lie_deepseek41_tensor;

typedef struct {
    lie_deepseek41_tensor hc_attn_fn, hc_attn_scale, hc_attn_base;
    lie_deepseek41_tensor attn_norm, attn_q_a, attn_q_a_norm, attn_q_b;
    lie_deepseek41_tensor attn_kv, attn_kv_a_norm, attn_sinks;
    lie_deepseek41_tensor attn_output_a, attn_output_b;
    lie_deepseek41_tensor attn_compressor_kv, attn_compressor_norm, attn_compressor_gate;
    lie_deepseek41_tensor indexer_attn_k, indexer_k_norm, indexer_attn_q_b, indexer_proj;
    lie_deepseek41_tensor engram_kv, engram_q_norm, engram_k_norm;
    lie_deepseek41_tensor hc_ffn_fn, hc_ffn_scale, hc_ffn_base, ffn_norm;
    lie_deepseek41_tensor ffn_gate_inp, ffn_exp_probs_b, ffn_exp_probs_vl;
    lie_deepseek41_tensor ffn_gate_exps, ffn_up_exps, ffn_down_exps;
    lie_deepseek41_tensor ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
} lie_deepseek41_layer_tensors;

typedef struct {
    uint32_t abi_version, struct_bytes;
    lie_deepseek41_config config;
    lie_deepseek41_tensor token_embedding, output_norm, output;
    lie_deepseek41_tensor engram_embeddings[LIE_DEEPSEEK41_ENGRAM_COUNT];
    lie_deepseek41_layer_tensors layers[LIE_DEEPSEEK41_LAYERS];
} lie_deepseek41_gguf_catalog;

#define LIE_DEEPSEEK41_EXPERT_PARTS 3u
typedef struct {
    uint32_t type, block_elements, block_bytes;
    uint64_t rows, columns, offset, bytes;
} lie_deepseek41_expert_part_plan;
typedef struct {
    uint32_t layer, expert, part_count;
    lie_deepseek41_expert_part_plan part[LIE_DEEPSEEK41_EXPERT_PARTS];
} lie_deepseek41_expert_operand_plan;

/* Synchronous, read-only tensor lookup seam shared by the GGUF reader and the
 * bounded CPU catalog fixture. Returned descriptors are borrowed for the
 * lifetime of the source file/inventory. */
typedef const lie_gguf_tensor_info *(*lie_deepseek41_tensor_lookup_fn)(
    const void *context, const char *name, size_t *index);

/* Strictly validates all required V4.1 Flash tensors and creates typed borrowed
 * descriptors. No payload reads; output unchanged on refusal. */
lie_status lie_deepseek41_tensor_catalog_build(
    lie_deepseek41_tensor_lookup_fn lookup, const void *context,
    const lie_deepseek41_config *config, lie_deepseek41_gguf_catalog *out,
    lie_error *error);

/* Validates metadata and tensor geometry through a pinned GGUF header. Does not
 * inspect/map payload. Returned tensor views borrow file; the caller retains
 * ownership and must keep it open through catalog use. */
lie_status lie_deepseek41_gguf_config_read(const lie_gguf_file *file,
                                            lie_deepseek41_config *out,
                                            lie_error *error);
lie_status lie_deepseek41_gguf_catalog_read(const lie_gguf_file *file,
                                             lie_deepseek41_gguf_catalog *out,
                                             lie_error *error);
/* Projects one dense layer*experts+expert key into exact gate/up/down GGUF
 * byte ranges. No payload read, allocation, file/device call or cache loan;
 * ranges borrow the catalog's tensor descriptors. It does not prove file bounds
 * or create a source owner; the caller must preserve/check the backing file.
 * This is layout metadata for a future owner, not an executable operand. */
lie_status lie_deepseek41_expert_plan(const lie_deepseek41_gguf_catalog *catalog,
                                      uint32_t key,
                                      lie_deepseek41_expert_operand_plan *out,
                                      lie_error *error);
#ifdef __cplusplus
}
#endif
#endif
