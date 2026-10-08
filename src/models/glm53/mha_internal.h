/* SPDX-License-Identifier: MIT */
#ifndef LIE_GLM53_MHA_INTERNAL_H
#define LIE_GLM53_MHA_INTERNAL_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Dense Flash window only. The C17 resource plan owns both expanded half
 * planes and one reused weight/projection workspace; no persistent repack. */
typedef struct lie_glm53_mha_plan {
    uint32_t position,tokens,prefix;
    size_t query_bytes,cache_bytes,weight_bytes,expanded_weight_bytes;
    size_t projection_offset,workspace_bytes;
} lie_glm53_mha_plan;
int lie_glm53_mha_eligible(uint32_t position,uint32_t tokens);
lie_status lie_glm53_mha_plan_make(uint32_t position,uint32_t tokens,
    lie_glm53_mha_plan *,lie_error *);
int lie_glm53_qwen_mha_launch(void *stream,const lie_glm53_mha_plan *,
    const float *q,const void *latent,const void *wk,const void *wv,
    void *expanded_k,void *expanded_v,void *workspace,float *out);
#ifdef __cplusplus
}
#endif
#endif
