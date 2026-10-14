/* SPDX-License-Identifier: MIT */
#ifndef LIE_GLM53_LATENT_PREFILL_INTERNAL_H
#define LIE_GLM53_LATENT_PREFILL_INTERNAL_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Sparse prefill only. Narrowed query/scores/statistics occupy retired expert scratch;
 * persistent latent storage and selection IDs keep their original layouts. */
typedef struct lie_glm53_latent_prefill_plan {
    uint32_t position,tokens,capacity,slice_tokens,score_stride;
    size_t query_bytes,latent_bytes,selected_bytes,score_offset,stats_offset,prob_offset,workspace_bytes;
} lie_glm53_latent_prefill_plan;
int lie_glm53_latent_prefill_eligible(uint32_t position,uint32_t tokens);
lie_status lie_glm53_latent_prefill_plan_make(uint32_t position,uint32_t tokens,
    uint32_t capacity,lie_glm53_latent_prefill_plan *,lie_error *);
int lie_glm53_qwen_latent_prefill_launch(void *stream,
    const lie_glm53_latent_prefill_plan *,const float *query,const void *latent,
    const int32_t *selected,void *workspace,float *out);
#ifdef __cplusplus
}
#endif
#endif
