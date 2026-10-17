/* SPDX-License-Identifier: MIT */
#ifndef LIE_GLM53_MATRIX_PLAN_H
#define LIE_GLM53_MATRIX_PLAN_H
#include "lie/glm53.h"
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif

/* These are actual admitted GGUF storage types, not a model-file label. */
enum {
    GLM53_GGUF_Q8_0 = 8,
    GLM53_GGUF_Q2_K = 10,
    GLM53_GGUF_Q4_K = 12,
    GLM53_GGUF_IQ2_XXS = 16,
    GLM53_GGUF_BF16 = 30
};
typedef enum {
    GLM53_MATRIX_GENERIC = 0,
    GLM53_MATRIX_QWEN_SINGLE = 1,
    GLM53_MATRIX_QWEN_DECODE_BATCH1 = 2,
    GLM53_MATRIX_QWEN_PAIR_PREFILL = 3,
    GLM53_MATRIX_QWEN_PAIR_DECODE = 4,
    GLM53_MATRIX_HC_DECODE = 5,
    GLM53_MATRIX_LOWRANK_DECODE = 6,
    GLM53_MATRIX_KDA_QKV_GROUP = 7
} lie_glm53_matrix_variant;
typedef enum {
    GLM53_MATRIX_SELECTED = 0,
    GLM53_MATRIX_PROFILE_DISABLED = 1,
    GLM53_MATRIX_STORAGE_UNSUPPORTED = 2,
    GLM53_MATRIX_K_UNALIGNED = 3,
    GLM53_MATRIX_PAIR_K_MISMATCH = 4,
    GLM53_MATRIX_PAIR_MEMBER_FALLBACK = 5,
    GLM53_MATRIX_GROUP_INELIGIBLE = 6
} lie_glm53_matrix_reason;
typedef struct {
    const lie_gguf_tensor *tensor;
    lie_glm53_role role;
    uint32_t bank;
    bool decode, qwen_prefill_enabled, qwen_decode_enabled;
    bool batch_prefill_enabled;
} lie_glm53_matrix_request;
typedef struct {
    lie_glm53_matrix_variant variant;
    lie_glm53_matrix_reason reason;
    uint32_t gguf_type, k, m, experts, bank, decode_split;
    bool decode;
} lie_glm53_matrix_plan;
typedef struct {
    lie_glm53_matrix_variant variant;
    lie_glm53_matrix_reason reason;
    lie_glm53_matrix_plan first, second;
} lie_glm53_matrix_pair_plan;
typedef struct {
    bool qwen_prefill_enabled, qwen_decode_enabled;
    bool batch_prefill_enabled, kda_qkv_group_enabled;
} lie_glm53_matrix_profile;
typedef struct {
    lie_glm53_matrix_plan plans[2][LIE_GLM53_ROLE_COUNT];
    uint8_t valid[LIE_GLM53_ROLE_COUNT];
    bool kda_qkv_grouped;
} lie_glm53_matrix_catalog;

/* The batched prefill graph resolves a coarse numerical route before calling
 * its existing operator planner and HIP launcher. This is not a GPU witness. */
typedef enum {
    GLM53_BATCH_Q8_RECON,
    GLM53_BATCH_Q8_DENSE,
    GLM53_BATCH_QWEN_MMQ,
    GLM53_BATCH_BF16_MATRIX,
    GLM53_BATCH_BF16_DIRECT,
    GLM53_BATCH_ROUTER_MATRIX,
    GLM53_BATCH_ROUTER_DIRECT,
    GLM53_BATCH_INVALID_BANK,
    GLM53_BATCH_UNSUPPORTED
} lie_glm53_batch_matrix_route;
typedef struct {
    const lie_gguf_tensor *tensor;
    lie_glm53_role role;
    uint32_t tokens;
    bool routed, unique;
    bool q8_recon_enabled, bf16_matrix_enabled, router_matrix_enabled;
} lie_glm53_batch_matrix_request;
typedef enum {
    GLM53_BATCH_PAIR_Q8_DENSE,
    GLM53_BATCH_PAIR_QWEN_MMQ
} lie_glm53_batch_matrix_pair_route;
typedef struct {
    uint32_t k, m;
} lie_glm53_heads_binding;
typedef struct {
    bool half_qkv, chunk;
} lie_glm53_kda_prefill_route;

/* Pure C17 planning: no allocation, payload read, GPU access or launch.
 * A valid but unsupported fast path resolves to the existing generic kernel.
 * Invalid binding geometry is an error and leaves the output unchanged. */
lie_status lie_glm53_matrix_plan_make(const lie_glm53_matrix_request *,
    lie_glm53_matrix_plan *,lie_error *);
lie_status lie_glm53_matrix_pair_plan_make(const lie_glm53_matrix_request *,
    const lie_glm53_matrix_request *,lie_glm53_matrix_pair_plan *,lie_error *);
/* Reuse plans resolved once from the admitted catalog at session open. */
lie_status lie_glm53_matrix_pair_plan_from_resolved(
    const lie_glm53_matrix_plan *,const lie_glm53_matrix_plan *,bool decode,
    lie_glm53_matrix_pair_plan *,lie_error *);
/* The grouped KDA decode route requires Q/K Q4_K and V Q8_0 at exact
 * original dimensions. A mismatch selects the existing separate projections. */
lie_status lie_glm53_kda_qkv_group_plan_make(const lie_gguf_tensor *q,
    const lie_gguf_tensor *k,const lie_gguf_tensor *v,bool decode,
    bool enabled,bool *grouped,lie_error *);
/* Kyojin decode groups F_A, beta and G_A only for their original Q8_0
 * storage and exact dimensions. Other layers keep separate projections. */
lie_status lie_glm53_kda_lowrank_group_plan_make(const lie_gguf_tensor *fa,
    const lie_gguf_tensor *beta,const lie_gguf_tensor *ga,bool decode,
    bool enabled,bool *grouped,lie_error *);
/* Only the reached multi-token host admission. Callers retain ordered
 * scratch checks, state/history publication and numerical launches. */
lie_glm53_kda_prefill_route lie_glm53_kda_prefill_route_make(uint32_t tokens,
    bool half_qkv_enabled,bool chunk_enabled);
/* Decode grouping falls back on a mismatch; half prefill reports its existing
 * binding error instead. Both use the same original Q4_K/Q8_0 contract. */
bool lie_glm53_kda_qkv_half_binding_matches(const lie_gguf_tensor *q,
    const lie_gguf_tensor *k,const lie_gguf_tensor *v);
bool lie_glm53_kda_packed_output_binding_matches(const lie_gguf_tensor *output);
/* Immutable role/phase catalog. Unbound or nonmatrix roles remain invalid;
 * all other plans derive from actual admitted GGUF tensors. No GPU work. */
lie_status lie_glm53_matrix_catalog_make(
    const lie_gguf_tensor *const roles[LIE_GLM53_ROLE_COUNT],
    const lie_glm53_matrix_profile *,lie_glm53_matrix_catalog *,lie_error *);
lie_status lie_glm53_matrix_catalog_from_model(const lie_glm53_model *,
    const lie_glm53_matrix_profile *,lie_glm53_matrix_catalog *,lie_error *);
lie_glm53_batch_matrix_route lie_glm53_batch_matrix_route_make(
    const lie_glm53_batch_matrix_request *);
/* Preserve the paired prefill priority: identical direct Q8 matrices use the
 * dense pair even when a single projection would select Q8 reconstruction.
 * All other pairs reach the original per-member binding and MMQ checks. */
lie_glm53_batch_matrix_pair_route lie_glm53_batch_matrix_pair_route_make(
    const lie_gguf_tensor *,const lie_gguf_tensor *,bool routed);
/* Same exact Q8_0 per-head binding for batch prefill and decode. Invalid
 * input leaves the output untouched; callers preserve their phase errors. */
bool lie_glm53_heads_binding_make(lie_glm53_role,const lie_gguf_tensor *,
    lie_glm53_heads_binding *);
/* Original compact-expert prefill and fused-decode tensor contract. */
bool lie_glm53_compact_expert_binding_matches(lie_glm53_role,
    const lie_gguf_tensor *);
#ifdef __cplusplus
}
#endif
#endif
