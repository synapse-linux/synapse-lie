/* SPDX-License-Identifier: MIT */
#ifndef LIE_GLM53_SESSION_STATE_H
#define LIE_GLM53_SESSION_STATE_H
#include "lie/glm53_session.h"
#include "gpu_internal.h"
#include "matrix_plan.h"
#include "session_internal.h"
#include <pthread.h>
#include <stdatomic.h>

#ifndef LIE_GLM53_QWEN_PROJECTIONS
#define LIE_GLM53_QWEN_PROJECTIONS 0
#endif
#ifndef LIE_GLM53_QWEN_PROJECTIONS_PREFILL
#define LIE_GLM53_QWEN_PROJECTIONS_PREFILL LIE_GLM53_QWEN_PROJECTIONS
#endif
#ifndef LIE_GLM53_QWEN_PROJECTIONS_DECODE
#define LIE_GLM53_QWEN_PROJECTIONS_DECODE LIE_GLM53_QWEN_PROJECTIONS
#endif
#ifndef LIE_GLM53_GPU_SCOPES
#define LIE_GLM53_GPU_SCOPES 0
#endif
#ifndef LIE_GLM53_GPU_SCOPES_PREFILL
#define LIE_GLM53_GPU_SCOPES_PREFILL LIE_GLM53_GPU_SCOPES
#endif
#ifndef LIE_GLM53_GPU_SCOPES_DECODE
#define LIE_GLM53_GPU_SCOPES_DECODE LIE_GLM53_GPU_SCOPES
#endif
#ifndef LIE_GLM53_FUSED_DECODE
#define LIE_GLM53_FUSED_DECODE (LIE_GLM53_QWEN_PROJECTIONS_DECODE && LIE_GLM53_GPU_SCOPES_DECODE)
#endif
#ifndef LIE_GLM53_GREEDY_DECODE
#define LIE_GLM53_GREEDY_DECODE 0
#endif
#ifndef LIE_GLM53_BATCH_PREFILL
#define LIE_GLM53_BATCH_PREFILL 0
#endif
#ifndef LIE_GLM53_MTP_PREDICTOR_HISTORY
#define LIE_GLM53_MTP_PREDICTOR_HISTORY 0
#endif
#ifndef LIE_GLM53_MTP_PRIME_NORMS
#define LIE_GLM53_MTP_PRIME_NORMS 0
#endif
#ifndef LIE_GLM53_PREFILL_CHUNK4096
#define LIE_GLM53_PREFILL_CHUNK4096 0
#endif
#ifndef LIE_GLM53_KYOJIN_KDA
#define LIE_GLM53_KYOJIN_KDA 0
#endif
#ifndef LIE_GLM53_KDA_QKV_F16
#define LIE_GLM53_KDA_QKV_F16 0
#endif
#ifndef LIE_GLM53_KYOJIN_KDA_DECODE_GROUP
#define LIE_GLM53_KYOJIN_KDA_DECODE_GROUP 0
#endif
#ifndef LIE_GLM53_Q8_RECON_HGEMM
#define LIE_GLM53_Q8_RECON_HGEMM 0
#endif
#ifndef LIE_GLM53_BF16_MATRIX
#define LIE_GLM53_BF16_MATRIX 0
#endif
#ifndef LIE_GLM53_ROUTER_MATRIX
#define LIE_GLM53_ROUTER_MATRIX 0
#endif
#ifndef LIE_GLM53_HC_SPLIT_COLLAPSE_DECODE
#define LIE_GLM53_HC_SPLIT_COLLAPSE_DECODE 0
#endif
#ifndef LIE_GLM53_HC_FUSED_DECODE
#define LIE_GLM53_HC_FUSED_DECODE 0
#endif
#ifndef LIE_GLM53_HC_FUSED_PREFILL
#define LIE_GLM53_HC_FUSED_PREFILL 0
#endif
#ifndef LIE_GLM53_HC_APPLY_FUSED_PREFILL
#define LIE_GLM53_HC_APPLY_FUSED_PREFILL 0
#endif
#ifndef LIE_GLM53_INDEX_CANDIDATE_DIAG
#define LIE_GLM53_INDEX_CANDIDATE_DIAG 0
#endif
#ifndef LIE_GLM53_DSA_DECODE_SPLIT
#define LIE_GLM53_DSA_DECODE_SPLIT 0
#endif
#if LIE_GLM53_KYOJIN_KDA
#include "kda_chunk_internal.h"
#endif

typedef lie_glm53_gpu_buffer buffer;
struct lie_glm53_session {
    const lie_glm53_model *model;
    lie_glm53_matrix_catalog matrix_catalog;
    lie_glm53_dispatch_observer *dispatch_observer;
#if LIE_GLM53_KYOJIN_KDA_DECODE_GROUP
    bool kda_lowrank_grouped[LIE_GLM53_LAYERS];
#endif
    lie_gguf_payload *payload;
    lie_glm53_gpu *gpu;
    buffer *mapping,*weights[LIE_GLM53_LAYERS][LIE_GLM53_ROLE_COUNT],*global[LIE_GLM53_ROLE_COUNT];
    buffer *conv[LIE_GLM53_TRUNK],*recurrent[LIE_GLM53_TRUNK];
    buffer *latent[LIE_GLM53_TRUNK],*pool[LIE_GLM53_TRUNK],*tail[LIE_GLM53_TRUNK];
    buffer *mtp_latent,*mtp_pool,*mtp_tail,*mtp_predictor_checkpoint_tail,*mtp_carry;
#if LIE_GLM53_MTP_PREDICTOR_HISTORY
    buffer *mtp_predictor_first_tail;
    uint32_t mtp_predictor_history_count;
#endif
    buffer *mtp_pending_hidden;
    buffer *mtp_argmax,*step_argmax;
    buffer *mtp_step_hidden_mapping;
    float *mtp_step_hidden;
    int last_logits_device_only;
    uint32_t mtp_position,mtp_predictor_checkpoint_position;
    int mtp_predictor_checkpoint_active,mtp_predictor_checkpoint_pending_valid;
    int mtp_pending_valid;
    int32_t mtp_predictor_checkpoint_pending_token,mtp_pending_token;
#if LIE_GLM53_BATCH_PREFILL
    buffer *mtp_checkpoint_conv[LIE_GLM53_TRUNK];
    buffer *mtp_checkpoint_recurrent[LIE_GLM53_TRUNK];
    buffer *mtp_checkpoint_tail[LIE_GLM53_TRUNK];
    buffer *mtp_history_conv_store[LIE_GLM53_TRUNK];
    buffer *mtp_history_recurrent_store[LIE_GLM53_TRUNK];
    buffer *mtp_history_tail_store[LIE_GLM53_TRUNK];
    buffer *mtp_history_conv[LIE_GLM53_TRUNK][LIE_GLM53_MTP_MAX_DRAFT];
    buffer *mtp_history_recurrent[LIE_GLM53_TRUNK][LIE_GLM53_MTP_MAX_DRAFT];
    buffer *mtp_history_tail[LIE_GLM53_TRUNK][LIE_GLM53_MTP_MAX_DRAFT];
    int32_t mtp_pending_tokens[LIE_GLM53_MTP_MAX_DRAFT];
    uint32_t mtp_checkpoint_position,mtp_pending_count;
    uint32_t mtp_state_history_count;
    int mtp_checkpoint_active;
#endif
    buffer *hc[3],*flat,*mix,*split,*collapsed,*norm,*attention,*ffn,*zero;
    buffer *q,*k,*v,*gate,*beta,*out_gate,*kda_out,*lowrank,*lowrank_gate;
    buffer *q_rank,*q_rank_norm,*dsa_q,*kv,*kv_norm,*q_low,*attended,*heads;
    buffer *index_raw,*index_gate,*index_q,*index_weights,*scores,*selected;
    buffer *dsa_decode_scratch;
    buffer *ff_gate,*ff_up,*ff_mid,*ff_shared,*ff_expert,*route_logits,*route_ids,*route_weights,*logits;
    buffer *qwen_scratch;
#if LIE_GLM53_BATCH_PREFILL
    buffer *batch[GB_BUFFERS];
    buffer *mtp_logits,*mtp_hidden;
    buffer *mtp_logits_rows[LIE_GLM53_MTP_MAX_DRAFT];
    buffer *mtp_hidden_rows[LIE_GLM53_MTP_MAX_DRAFT];
    lie_glm53_batch_plan batch_plan;
    float *pending_logits;
    float *pending_mtp_logits,*pending_mtp_hidden;
#endif
    uint32_t context,position;
    lie_glm53_phase phase;
    int mtp_enabled;
    pthread_t owner;
    atomic_bool cancelled;
    int failed;
};
#endif
