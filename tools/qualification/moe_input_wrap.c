/* SPDX-License-Identifier: MIT */
#include "moe_input_trace.h"
#include "lie/hip_qwen_f16_projection.h"
#include "lie/hip_qwen_q8_gemm.h"
#include "lie/hip_qwen_token_ops.h"
_Static_assert(sizeof(void *)==8&&sizeof(size_t)==8,"Linux LP64 ABI");
extern uint32_t hipMemcpyDtoHAsync(void *,void *,size_t,void *);
extern uint32_t hipStreamSynchronize(void *);
static _Thread_local lie_qual_mi_trace *sink;
void lie_qual_mi_wrap_bind(lie_qual_mi_trace *p){sink=p;}
uint32_t lie_qual_mi_hip_copy(void *ctx,void *to,const void *from,size_t n,void *s){
    (void)ctx;return hipMemcpyDtoHAsync(to,(void *)from,n,s);
}
uint32_t lie_qual_mi_hip_drain(void *ctx,void *s){(void)ctx;return hipStreamSynchronize(s);}
extern bool __real_lie_hip_qwen_f16_hc_mix(lie_qwen_f16_projection_kind,const void *,const void *,const void *,const float *,float *,void *,void *,float *,uint32_t,uint32_t,uint32_t,void *);
bool __wrap_lie_hip_qwen_f16_hc_mix(lie_qwen_f16_projection_kind kind,const void *up,const void *low,const void *xn,
    const float *w,float *mixed,void *half,void *q8,float *inject,uint32_t n,uint32_t hidden,uint32_t rank,void *s){
    bool ok=__real_lie_hip_qwen_f16_hc_mix(kind,up,low,xn,w,mixed,half,q8,inject,n,hidden,rank,s);
    if(sink)(void)lie_qual_mi_mix(sink,kind,mixed,half,q8,n,hidden,rank,s,ok);
    return ok;
}
extern lie_status __real_lie_matrix_runtime_execute(lie_matrix_runtime *,const lie_matrix_plan *,const void *,const void *,float *,lie_error *);
lie_status __wrap_lie_matrix_runtime_execute(lie_matrix_runtime *rt,const lie_matrix_plan *p,const void *w,const void *x,float *out,lie_error *e){
    lie_status status=__real_lie_matrix_runtime_execute(rt,p,w,x,out,e);
    if(sink)(void)lie_qual_mi_matrix(sink,p,w,x,out,status);
    return status;
}
extern bool __real_lie_hip_qwen_router(const float *,uint32_t,int32_t *,float *,uint32_t,uint32_t,uint32_t,void *);
bool __wrap_lie_hip_qwen_router(const float *logits,uint32_t stride,int32_t *ids,float *weights,uint32_t n,uint32_t experts,uint32_t used,void *s){
    bool ok=__real_lie_hip_qwen_router(logits,stride,ids,weights,n,experts,used,s);
    if(sink)(void)lie_qual_mi_topk(sink,logits,stride,ids,weights,n,experts,used,s,ok);
    return ok;
}
extern bool __real_lie_hip_qwen_shared_q8_pair_half(const void *,const void *,const void *,void *,uint32_t,size_t,size_t,void *);
bool __wrap_lie_hip_qwen_shared_q8_pair_half(const void *g,const void *u,const void *x,void *y,uint32_t n,size_t m,size_t k,void *s){
    bool ok=__real_lie_hip_qwen_shared_q8_pair_half(g,u,x,y,n,m,k,s);
    if(sink)(void)lie_qual_mi_pair(sink,g,u,x,y,n,m,k,s,ok);
    return ok;
}
extern bool __real_lie_hip_qwen_dense_f16(const void *,const void *,float *,size_t,size_t,size_t,void *);
bool __wrap_lie_hip_qwen_dense_f16(const void *w,const void *x,float *y,size_t n,size_t m,size_t k,void *s){
    bool ok=__real_lie_hip_qwen_dense_f16(w,x,y,n,m,k,s);
    if(sink)(void)lie_qual_mi_down(sink,w,x,y,n,m,k,s,ok);
    return ok;
}
