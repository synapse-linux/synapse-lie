/* SPDX-License-Identifier: MIT */
#include "lie/qwen_matrix.h"
#include <stdio.h>
static lie_status invalid(lie_error *e,const char *message){
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}

lie_status lie_qwen_dense_route_make(const lie_qwen_dense_request *r,
                                    lie_qwen_dense_route *out,lie_error *error) {
    if(!r||!out||!r->k||!r->m||!r->rows)
        return invalid(error,"Invalid Qwen dense route geometry");
    const bool matrix=lie_qwen_matrix_rows(r->prefill,r->rows);
    lie_qwen_dense_route route;
    switch(r->storage_type){
    case LIE_GGUF_Q8_0:
        if(r->k%32)return invalid(error,"Invalid Qwen Q8 dense block geometry");
        if(!matrix)route=LIE_QWEN_DENSE_Q8_VEC;
        else if(r->m>=2048&&r->k<=2560&&r->k<=r->max_half_cols)
            route=LIE_QWEN_DENSE_Q8_F16;
        else route=LIE_QWEN_DENSE_Q8_I8;
        break;
    case LIE_GGUF_F32:
        route=matrix?LIE_QWEN_DENSE_F32_BLAS:LIE_QWEN_DENSE_SMALL;break;
    case LIE_GGUF_F16:
        route=matrix?LIE_QWEN_DENSE_F16_BLASLT:LIE_QWEN_DENSE_SMALL;break;
    case LIE_GGUF_BF16:
        route=matrix?LIE_QWEN_DENSE_BF16_BLASLT:LIE_QWEN_DENSE_SMALL;break;
    default:
        if(error)snprintf(error->message,sizeof(error->message),"Unsupported Qwen dense storage route");
        return LIE_UNSUPPORTED;
    }
    *out=route;
    return LIE_OK;
}
