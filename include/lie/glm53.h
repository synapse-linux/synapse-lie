/* SPDX-License-Identifier: MIT */
#ifndef LIE_GLM53_H
#define LIE_GLM53_H
#include "lie/gguf.h"
#include "lie/state.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_GLM53_CONTRACT 1u
#define LIE_GLM53_LAYERS 46u
#define LIE_GLM53_TRUNK 45u
#define LIE_GLM53_GLOBAL_LAYER UINT32_MAX
typedef enum {
#define GLM_ROLE(id, name, group, type, rank, a, b, c) LIE_GLM53_##id,
#include "lie/glm53_roles.def"
#undef GLM_ROLE
    LIE_GLM53_ROLE_COUNT
} lie_glm53_role;
typedef enum { LIE_GLM53_KDA=0, LIE_GLM53_DSA=1 } lie_glm53_layer_kind;
typedef struct lie_glm53_model lie_glm53_model;
typedef struct {
    uint32_t contract, layers, trunk_layers, mtp_layers, kda_layers, dsa_layers;
    uint32_t context_tokens, hidden, vocab, experts, selected_experts;
    uint32_t bos, padding, stop[3];
    float rms_epsilon, hc_epsilon, routed_scale, swiglu_limit, kda_gate_lower_bound;
    uint64_t all_weights_bytes, text_weights_bytes;
    /* This slice binds weights/state only. None of these implies execution. */
    uint32_t ar_ready, mtp_ready, vision_ready;
} lie_glm53_info;
/* On success transfers catalog ownership and sets *catalog=NULL. On failure
 * leaves the input catalog owned by caller and sets *out=NULL. No payload access. */
lie_status lie_glm53_model_admit(lie_gguf_catalog **catalog, lie_glm53_model **out, lie_error *);
void lie_glm53_model_close(lie_glm53_model **);
/* Sessions must retire before the borrowed catalog. Failure retains *model;
 * after close begins only explicit retirement retry is permitted. */
lie_status lie_glm53_model_close_checked(lie_glm53_model **,lie_error *);
const lie_glm53_info *lie_glm53_model_info(const lie_glm53_model *);
const lie_gguf_catalog *lie_glm53_model_catalog(const lie_glm53_model *);
const lie_gguf_tensor *lie_glm53_weight(const lie_glm53_model *, uint32_t layer, lie_glm53_role);
int lie_glm53_is_stop(const lie_glm53_model *, uint32_t token);
lie_status lie_glm53_require_execution(const lie_glm53_model *, lie_error *);

/* Persistent AR state only: excludes weights, kernel scratch, activations,
 * allocator overhead and rollback copies. No allocation/memory-fit claim.
 * FP32 KDA; F16 latent512 and pooled index keys; FP32 index tail. Same precision
 * as the pinned antirez GPU graph. MTP has a distinct future session. */
typedef struct {
    uint32_t context_tokens, pooled_capacity;
    uint64_t kda_bytes, latent_bytes, pooled_bytes, tail_bytes;
    uint64_t token_logits_bytes, total_bytes;
} lie_glm53_state_capacity;
lie_status lie_glm53_state_plan(const lie_glm53_model *, uint32_t context_tokens,
                              lie_glm53_state_capacity *, lie_error *);
/* Snapshot layout, not a serializer or transfer implementation. Only valid rows
 * are described, including all four tail slots to preserve ring state. Domain
 * must be the unique live model/configuration domain assigned by the executor.
 * Row-major state shapes; GGUF weight shapes have a separate order.
 * At a completed AR boundary: tokens = latent rows, pooled rows=floor(tokens/4),
 * tail frontier=tokens%4. Cancel/rollback must restore before publishing one. */
#define LIE_GLM53_STATE_REPRESENTATION 0x474c5301u
#define LIE_GLM53_STATE_LATENT (LIE_STATE_MODEL_COMPONENT + 0x5300u)
#define LIE_GLM53_STATE_POOL (LIE_STATE_MODEL_COMPONENT + 0x5301u)
#define LIE_GLM53_STATE_TAIL (LIE_STATE_MODEL_COMPONENT + 0x5302u)
lie_status lie_glm53_state_describe(const lie_glm53_model *, uint64_t domain,
                                  uint32_t tokens, uint32_t context_tokens,
                                  uint32_t prefill_chunk, lie_state_layout *, lie_error *);
/* Verifies every section and model-specific frontier before a future transfer.
 * Does not mutate the destination, accept Qwen/KVC state, or claim restore ready. */
lie_status lie_glm53_state_accept(const lie_glm53_model *, uint64_t domain,
                               uint32_t context_tokens, uint32_t prefill_chunk,
                               const lie_state_layout *, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
