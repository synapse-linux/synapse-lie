/* SPDX-License-Identifier: MIT */
#ifndef LIE_GLM53_KDA_CHUNK_INTERNAL_H
#define LIE_GLM53_KDA_CHUNK_INTERNAL_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Component candidate. All transient regions are byte offsets into one
 * caller-owned workspace; there is no allocation or persistent BF16 state. */
typedef struct lie_glm53_kda_chunk_plan {
    uint32_t heads,tokens;
    size_t q,k,v,gate,beta,akk,aqk,output,state,workspace_bytes;
} lie_glm53_kda_chunk_plan;
lie_status lie_glm53_kda_chunk_make(uint32_t heads,uint32_t tokens,
    lie_glm53_kda_chunk_plan *,lie_error *);
int lie_glm53_kda_chunk_launch(void *stream,
    const lie_glm53_kda_chunk_plan *,float *const *buffers,void *workspace,
    void *packed_output,int half_qkv);
#ifdef __cplusplus
}
#endif
#endif
