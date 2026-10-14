/* SPDX-License-Identifier: MIT */
#ifndef LIE_GLM53_SESSION_INTERNAL_H
#define LIE_GLM53_SESSION_INTERNAL_H
#include "lie/glm53_session.h"
#include "matrix_plan.h"

/* The provider owns this catalog for the model lifetime. Sessions copy its
 * admitted choices, so the reported kernel plan and numerical dispatch agree.
 * Standalone session callers continue to resolve their own catalog. */
lie_status lie_glm53_session_open_resolved(const lie_glm53_model *model,
    const lie_glm53_matrix_catalog *catalog,uint32_t context_tokens,
    uint32_t prefill_chunk_tokens,bool mtp,lie_glm53_session **out,lie_error *e);
#endif
