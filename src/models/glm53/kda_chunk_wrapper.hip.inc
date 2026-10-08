/* SPDX-License-Identifier: MIT */
#include "kda_chunk_internal.h"
extern "C" lie_status lie_glm53_gpu_kda_chunk(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *const *b,lie_glm53_gpu_buffer *scratch,
    uint32_t heads,uint32_t tokens,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
#if !LIE_GLM53_QWEN_MMQ
    (void)b;(void)scratch;(void)heads;(void)tokens;
    return fail(e,LIE_UNSUPPORTED,"Flash chunk KDA is not compiled");
#else
    lie_glm53_kda_chunk_plan plan;
    s=lie_glm53_kda_chunk_make(heads,tokens,&plan,e);if(s!=LIE_OK)return s;
    if(!b || !has(g,scratch,plan.workspace_bytes,true) ||
       (reinterpret_cast<uintptr_t>(scratch->data)&255) || overlaps(scratch,g->routes_buffer))
        return fail(e,LIE_INVALID,"Invalid Flash chunk KDA workspace");
    size_t p=(size_t)heads*128,a=p*tokens;
    const size_t count[GLM_KDA_BUFFERS]={a,9*p,128*p,a,a,a,a,(size_t)heads*tokens,a,
        4*p,4*p,4*p,heads,p,128};
    float *raw[GLM_KDA_BUFFERS];
    for(unsigned i=0;i<GLM_KDA_BUFFERS;++i) {
        if(!has(g,b[i],count[i]*4,i<3) || (reinterpret_cast<uintptr_t>(b[i]->data)&15) ||
           overlaps(b[i],scratch) || overlaps(b[i],g->routes_buffer))
            return fail(e,LIE_INVALID,"Invalid Flash chunk KDA buffer");
        for(unsigned j=0;j<i;++j)if(overlaps(b[i],b[j]))
            return fail(e,LIE_INVALID,"Aliased Flash chunk KDA buffers");
        raw[i]=b[i]->data;
    }
    s=checked(g,static_cast<hipError_t>(lie_glm53_kda_chunk_launch(g->stream,&plan,raw,scratch->data)),e);
    return s==LIE_OK?complete(g,e):s;
#endif
}
