/* SPDX-License-Identifier: MIT */
#ifndef LIE_GLM53_SESSION_H
#define LIE_GLM53_SESSION_H
#include "lie/glm53.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Owned C17 causal GLM graph, linked only with the explicit HIP composition.
 * Numerical ports have private C interfaces; no upstream executor types.
 * Model is borrowed and must outlive session. Open touches original weights
 * and GPU resources; caller must hold the coordinated GPU lease. */
typedef struct lie_glm53_session lie_glm53_session;
/* Qwen candidate scratch is18436 ephemeral GPU bytes beyond persistent-state
 * capacity. It is owned until close; prepared groups complete before reuse.
 * Its Q8_1 activation arithmetic requires separate model qualification. */
typedef enum lie_glm53_phase {LIE_GLM53_PREFILL, LIE_GLM53_DECODE} lie_glm53_phase;
#define LIE_GLM53_MTP_MAX_DRAFT 3u
lie_status lie_glm53_session_open(const lie_glm53_model *, uint32_t context_tokens,
                                lie_glm53_session **, lie_error *);
/* MTP admission uses the same trunk session plus an independently owned
 * layer-45 DSA frontier. Ordinary AR sessions do not allocate predictor state. */
lie_status lie_glm53_session_open_mtp(const lie_glm53_model *, uint32_t context_tokens,
                                    lie_glm53_session **, lie_error *);
lie_status lie_glm53_session_close(lie_glm53_session **, lie_error *);
/* One completed causal token, including all45 trunk layers. No automatic BOS,
 * chat rendering, sampling, MTP or CPU model forward. Full output capacity is
 * checked before mutation. A numerical error/cancel poisons this session:
 * recurrent/cache mutations are never silently retried as a fresh token. */
lie_status lie_glm53_session_step(lie_glm53_session *, int32_t token,
                                float *logits, size_t capacity, lie_error *);
/* Explicit operation phase, never inferred from token count or tail length.
 * Prefill tails retain prefill dispatch even when only one token remains.
 * Legacy step selects the conservative prefill projection grouping.
 * The Qwen candidate uses its four-row Q2 down kernel only for decode. */
lie_status lie_glm53_session_step_phase(lie_glm53_session *, lie_glm53_phase,
    int32_t token, float *logits, size_t capacity, lie_error *);
/* Known causal prompt tokens: validate the entire input before mutation and
 * compute/download logits only for the final token. All 45 trunk layers and
 * state updates still execute for every token. Default composition is the
 * token loop; explicit unqualified BATCH_PREFILL evaluates up to2048 tokens
 * layer-wise with owned scratch and causal state. It drains the whole suffix
 * before publishing position/logits. A partial failure poisons the session.
 * GPU/model acceptance is separate. */
lie_status lie_glm53_session_prefill(lie_glm53_session *, const int32_t *tokens,
    size_t count, float *logits, size_t capacity, lie_error *);
/* MTP target-verification slice. Processes at most three proposed tokens and
 * returns each position's target logits plus the post-output-norm trunk hidden
 * rows needed by the embedded predictor. Logit row i predicts after token i;
 * the first proposal is checked against the frontier logits from before this
 * call. It advances state through every supplied token and holds a pending
 * decision; call `lie_glm53_session_mtp_commit_prefix` before any later step
 * or prefill. Partial acceptance restores KDA state and the DSA tail, then
 * replays only the accepted target prefix. */
lie_status lie_glm53_session_prefill_mtp_capture(lie_glm53_session *,
    const int32_t *tokens,size_t count,float *position_logits,
    size_t logits_capacity,float *target_hidden,size_t hidden_capacity,
    lie_error *);
/* Commit the accepted target prefix after MTP capture. A partial or empty
 * prefix restores KDA state and the DSA rolling tail, then replays only the
 * accepted target tokens. */
lie_status lie_glm53_session_mtp_commit_prefix(lie_glm53_session *,
    uint32_t accepted_tokens,lie_error *);
uint32_t lie_glm53_session_position(const lie_glm53_session *);
/* The only cross-thread operation; close/step remain on the opening thread.
 * Cancellation is observed between layers. Admitted device work drains before
 * a step/prefill returns, including the explicit GPU-scope candidate. */
void lie_glm53_session_cancel(lie_glm53_session *);
#ifdef __cplusplus
}
#endif
#endif
