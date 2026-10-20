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

static bool gated_down_f16(const lie_qwen_gated_dense_request *r) {
    const lie_qwen_dense_request down={r->down.storage_type,r->down.k,
        r->down.m,r->rows,r->prefill,r->max_half_cols};
    lie_qwen_dense_route route;
    return lie_qwen_dense_route_make(&down,&route,NULL)==LIE_OK &&
        route==LIE_QWEN_DENSE_Q8_F16;
}

bool lie_qwen_shared_rows_candidate(const lie_qwen_gated_dense_request *r) {
    return r && !r->prefill && r->has_down && r->rows >= 2 &&
           r->rows <= LIE_QWEN_VEC_BATCH && r->rows <= r->max_batch &&
           r->up.storage_type == LIE_GGUF_Q8_0 &&
           r->gate.storage_type == LIE_GGUF_Q8_0 &&
           r->down.storage_type == LIE_GGUF_Q8_0 &&
           r->up.k == 2560 && r->up.m == 640 &&
           r->gate.k == 2560 && r->gate.m == 640 &&
           r->down.k == 640 && r->down.m == 2560;
}

lie_qwen_gated_dense_route lie_qwen_gated_dense_pre_route(
    const lie_qwen_gated_dense_request *r) {
    if(!r)return LIE_QWEN_GATED_GENERIC;
    if(!lie_qwen_matrix_rows(r->prefill,r->rows) &&
       r->up.storage_type==LIE_GGUF_Q8_0 &&
       r->gate.storage_type==LIE_GGUF_Q8_0 &&
       r->up.m==r->gate.m && r->up.k==r->gate.k)
        return LIE_QWEN_GATED_VEC_PAIR;
    if(r->rows>=96 && r->rows<=r->max_batch && r->has_down &&
       r->up.storage_type==LIE_GGUF_Q8_0 &&
       r->gate.storage_type==LIE_GGUF_Q8_0 &&
       r->up.m==640 && r->gate.m==r->up.m &&
       r->up.k==2560 && r->gate.k==r->up.k &&
       r->down.k==r->up.m && gated_down_f16(r))
        return LIE_QWEN_GATED_SHARED_HALF;
    return LIE_QWEN_GATED_GENERIC;
}

lie_qwen_gated_dense_route lie_qwen_gated_dense_activation_route(
    const lie_qwen_gated_dense_request *r) {
    if(!r || !r->has_down || r->down.k!=r->up.m ||
       !lie_qwen_matrix_rows(r->prefill,r->rows) ||
       r->rows>r->max_batch)return LIE_QWEN_GATED_GENERIC;
    if(gated_down_f16(r))return LIE_QWEN_GATED_HALF_ACT;
    if(r->down.storage_type==LIE_GGUF_Q8_0)return LIE_QWEN_GATED_Q8_ACT;
    return LIE_QWEN_GATED_GENERIC;
}
