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

bool lie_qwen_f16_stack_ar_eligible(const lie_qwen_dense_request *request, lie_qwen_dense_route route,
                                    bool ordinary_decode, uintptr_t weights, uintptr_t input) {
    return ordinary_decode && route == LIE_QWEN_DENSE_SMALL && request && !request->prefill &&
           request->storage_type == LIE_GGUF_F16 && request->rows == 1 && request->k == 2560 &&
           (request->m == 96 || request->m == 513) && weights && input &&
           weights % 8 == 0 && input % 16 == 0;
}

static bool gated_down_f16(const lie_qwen_gated_dense_request *r) {
    const lie_qwen_dense_request down={r->down.storage_type,r->down.k,
        r->down.m,r->rows,r->prefill,r->max_half_cols};
    lie_qwen_dense_route route;
    return lie_qwen_dense_route_make(&down,&route,NULL)==LIE_OK &&
        route==LIE_QWEN_DENSE_Q8_F16;
}

static bool original_shared_q8(const lie_qwen_gated_dense_request *r) {
    return r && !r->prefill && r->has_down && r->rows <= r->max_batch &&
           r->up.storage_type == LIE_GGUF_Q8_0 &&
           r->gate.storage_type == LIE_GGUF_Q8_0 &&
           r->down.storage_type == LIE_GGUF_Q8_0 &&
           r->up.k == 2560 && r->up.m == 640 &&
           r->gate.k == 2560 && r->gate.m == 640 &&
           r->down.k == 640 && r->down.m == 2560;
}

bool lie_qwen_shared_rows_candidate(const lie_qwen_gated_dense_request *r) {
    return original_shared_q8(r) && r->rows >= 2 && r->rows <= LIE_QWEN_VEC_BATCH;
}

bool lie_qwen_shared_gate_pack_candidate(const lie_qwen_gated_dense_request *r,
                                        bool ordinary_decode) {
    return ordinary_decode && original_shared_q8(r) && r->rows == 1;
}

bool lie_qwen_shared_gate_pack_default(uint32_t position) {
    /* Four original PP2048/TG128 corpus-walk suffixes through 8K. */
    return position >= 2048 && position < 8192 + 128 && position % 2048 < 128;
}

uint64_t lie_qwen_shared_gate_pack_graph_key(uint64_t trunk, bool enabled) {
    return enabled ? trunk | (UINT64_C(1) << 50) : trunk;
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
