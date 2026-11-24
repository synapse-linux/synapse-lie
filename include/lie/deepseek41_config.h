/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_CONFIG_H
#define LIE_DEEPSEEK41_CONFIG_H
#include "lie/deepseek41_layout.h"
#include "lie/model_metadata.h"
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_DEEPSEEK41_CONFIG_ABI 1u
#define LIE_DEEPSEEK41_KV_SOURCE_COUNT 4u
#define LIE_DEEPSEEK41_INDEX_SOURCE_COUNT 8u
#define LIE_DEEPSEEK41_ENGRAM_COUNT 2u

typedef struct {
    uint32_t abi_version, struct_bytes;
    uint32_t layers, hidden, vocabulary, expert_width;
    uint32_t experts, experts_per_token, shared_experts;
    uint32_t context, attention_heads, kv_heads, head_dim, rotary_dim, sliding_window;
    uint32_t query_rank, output_rank, output_groups;
    uint32_t index_heads, index_head_dim, index_topk;
    uint32_t hyper_connections, sinkhorn_iterations;
    uint32_t candidate_source_layer, candidate_topk_blocks, candidate_block_size;
    uint32_t compression_ratios[LIE_DEEPSEEK41_LAYERS];
    uint32_t kv_source_layers[LIE_DEEPSEEK41_KV_SOURCE_COUNT];
    uint32_t index_source_layers[LIE_DEEPSEEK41_INDEX_SOURCE_COUNT];
    uint32_t engram_layers[LIE_DEEPSEEK41_ENGRAM_COUNT];
    uint64_t engram_rows[LIE_DEEPSEEK41_ENGRAM_COUNT];
    double rms_epsilon, hyper_connection_epsilon, swiglu_limit;
    double routed_scaling, rope_theta, compressed_rope_theta;
    double rope_scale, rope_beta_fast, rope_beta_slow, rope_original_context;
    uint32_t norm_topk_prob;
} lie_deepseek41_config;

/* Strict metadata-only admission for the pinned DeepSeek V4.1 Flash layout.
 * It reads no tensors/payload and allocates nothing. Every required architecture
 * value is checked against the pinned model contract. On failure *out is intact. */
lie_status lie_deepseek41_config_read(const lie_model_metadata *,
                                      lie_deepseek41_config *, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
