/* SPDX-License-Identifier: MIT */
/* Selected MIT Gufo f783fedb vision heuristic and fallback policy. */
#include "lie/qwen_vision_matrix.h"
#include <limits.h>
#include <stdio.h>
static lie_status fail(lie_error *e,lie_status rc,const char *text) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",text);
    return rc;
}
lie_status lie_qwen_vision_algorithm(uint32_t rows,uint32_t m,uint32_t k,
    const lie_qwen_vision_candidate *c,size_t count,size_t workspace,
    size_t *selected,lie_error *e) {
    if(!rows||!m||!k||rows>INT_MAX||m>INT_MAX||k>INT_MAX||!selected||
       (count&&!c)||count>LIE_QWEN_VISION_ALGORITHMS)
        return fail(e,LIE_INVALID,"Invalid vision heuristic geometry/results");
    if(!count)return fail(e,LIE_UNSUPPORTED,"No vision matrix candidate");
    size_t rank;
    if(rows>=256)rank=m<=1024?4:((uint64_t)k>=3*(uint64_t)m?5:4);
    else {
        const uint64_t tall=rows>=128?k:2*(uint64_t)k;
        rank=m>tall||(uint64_t)k>=3*(uint64_t)m?5:count-1;
    }
    if(rank<count&&c[rank].supported&&c[rank].workspace_bytes<=workspace){*selected=rank;return LIE_OK;}
    for(size_t i=0;i<count;++i) {
        if(c[i].supported&&c[i].workspace_bytes<=workspace){*selected=i;return LIE_OK;}
    }
    return fail(e,LIE_UNSUPPORTED,"No usable vision matrix candidate");
}
lie_status lie_qwen_vision_gemm(lie_matrix_runtime *r,const void *weights,
    const void *input,float *output,uint32_t rows,uint32_t m,uint32_t k,lie_error *e) {
    lie_matrix_plan key={LIE_QWEN_VISION_LT,30,m,rows,k,true};
    lie_status rc=lie_matrix_runtime_execute(r,&key,weights,input,output,e);
    if(rc!=LIE_UNSUPPORTED)return rc;
    lie_matrix_runtime_info info;
    lie_status status=lie_matrix_runtime_inspect(r,&info,e);if(status)return status;
    if(info.closing)return LIE_BACKEND_FAILED; /* Preserve the partial-close detail. */
    key.variant=LIE_QWEN_VISION_BLAS;key.cached=false;
    if(e)e->message[0]=0;
    return lie_matrix_runtime_execute(r,&key,weights,input,output,e);
}
lie_status lie_qwen_vision_attention_qk(lie_matrix_runtime *r,const void *keys,
    const void *queries,float *scores,uint32_t count,uint32_t rows,lie_error *e) {
    if(!count||!rows||rows>count)return fail(e,LIE_INVALID,"Invalid vision attention rows");
    const lie_matrix_plan key={LIE_QWEN_VISION_QK,30,count,rows,LIE_QWEN_VISION_HEAD_DIM,false};
    return lie_matrix_runtime_execute(r,&key,keys,queries,scores,e);
}
lie_status lie_qwen_vision_attention_pv(lie_matrix_runtime *r,const void *values,
    const void *probabilities,float *output,uint32_t count,uint32_t rows,lie_error *e) {
    if(!count||!rows||rows>count)return fail(e,LIE_INVALID,"Invalid vision attention rows");
    const lie_matrix_plan key={LIE_QWEN_VISION_PV,30,LIE_QWEN_VISION_HEAD_DIM,rows,count,false};
    return lie_matrix_runtime_execute(r,&key,values,probabilities,output,e);
}
