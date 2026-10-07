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
lie_status lie_glm53_session_open(const lie_glm53_model *, uint32_t context_tokens,
                                lie_glm53_session **, lie_error *);
lie_status lie_glm53_session_close(lie_glm53_session **, lie_error *);
/* One completed causal token, including all45 trunk layers. No automatic BOS,
 * chat rendering, sampling, MTP or CPU model forward. Full output capacity is
 * checked before mutation. A numerical error/cancel poisons this session:
 * recurrent/cache mutations are never silently retried as a fresh token. */
lie_status lie_glm53_session_step(lie_glm53_session *, int32_t token,
                                float *logits, size_t capacity, lie_error *);
uint32_t lie_glm53_session_position(const lie_glm53_session *);
/* The only cross-thread operation; close/step remain on the opening thread.
 * Cancellation is observed between completed device operators/layers. */
void lie_glm53_session_cancel(lie_glm53_session *);
#ifdef __cplusplus
}
#endif
#endif
