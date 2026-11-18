/* SPDX-License-Identifier: MIT */
#include "moe_routed_trace.h"
#include "lie/hip_qwen_routed.h"
#include "lie/hip_qwen_token_ops.h"
#include "lie/hip_qwen_hc.h"
static _Thread_local lie_qual_mr_trace *sink;
void lie_qual_mr_wrap_bind(lie_qual_mr_trace *p){sink=p;}
extern bool __real_lie_hip_qwen_routed_compact(const int32_t *,const uint32_t *,int32_t *,int32_t *,int32_t *,int32_t *,uint32_t,uint32_t,uint32_t,void *);
bool __wrap_lie_hip_qwen_routed_compact(const int32_t *ids,const uint32_t *counts,int32_t *bounds,int32_t *cursors,
    int32_t *tokens,int32_t *slots,uint32_t n,uint32_t used,uint32_t experts,void *s){
    bool ok=__real_lie_hip_qwen_routed_compact(ids,counts,bounds,cursors,tokens,slots,n,used,experts,s);
    if(sink)(void)lie_qual_mr_compact(sink,ids,counts,bounds,tokens,slots,n,used,experts,s,ok);
    return ok;
}
extern bool __real_lie_hip_qwen_routed(const lie_qwen_routed_request *,const lie_qwen_routed_bindings *,void *);
bool __wrap_lie_hip_qwen_routed(const lie_qwen_routed_request *r,const lie_qwen_routed_bindings *b,void *s){
    bool ok=__real_lie_hip_qwen_routed(r,b,s);
    if(sink){(void)lie_qual_mr_routed(sink,r,b,s,ok);}return ok;
}
extern bool __real_lie_hip_qwen_routed_scaled_pack(const float *,void *,float *,uint32_t,uint32_t,void *);
bool __wrap_lie_hip_qwen_routed_scaled_pack(const float *x,void *y,float *inv,uint32_t n,uint32_t k,void *s){
    bool ok=__real_lie_hip_qwen_routed_scaled_pack(x,y,inv,n,k,s);
    if(sink){(void)lie_qual_mr_pack(sink,x,y,inv,n,k,s,ok);}return ok;
}
extern bool __real_lie_hip_qwen_moe_epilogue(lie_qwen_token_operation,const void *,const float *,const float *,const float *,uint32_t,float *,uint32_t,uint32_t,uint32_t,void *);
bool __wrap_lie_hip_qwen_moe_epilogue(lie_qwen_token_operation op,const void *x,const float *w,
    const float *shared,const float *gate,uint32_t stride,float *out,uint32_t n,uint32_t used,uint32_t h,void *s){
    if(sink)(void)lie_qual_mr_final(sink,1,true,x,w,shared,gate,stride,out,NULL,0,NULL,NULL,NULL,n,used,h,0,s,true);
    bool ok=__real_lie_hip_qwen_moe_epilogue(op,x,w,shared,gate,stride,out,n,used,h,s);
    if(sink){(void)lie_qual_mr_final(sink,1,false,x,w,shared,gate,stride,out,NULL,0,NULL,NULL,NULL,n,used,h,0,s,ok);}return ok;
}
/* No wrapper changes native status or implements fallback. A failed observer
 * becomes sticky and is checked separately after the borrowed stream retires. */
#define DEFERRED(NAME,EXPERT,KIND) \
extern bool __real_##NAME(float *,EXPERT,const float *,const float *,const float *,uint32_t,uint32_t,const float *,uint32_t,const float *,float *,uint32_t,uint32_t,uint32_t,float,void *,void *); \
bool __wrap_##NAME(float *res,EXPERT x,const float *w,const float *shared,const float *gate,uint32_t stride,uint32_t used,const float *inject,uint32_t parts,const float *gamma,float *normal,uint32_t n,uint32_t h,uint32_t streams,float eps,void *s,void *half){ \
    if(sink)(void)lie_qual_mr_final(sink,KIND,true,x,w,shared,gate,stride,res,inject,parts,gamma,normal,half,n,used,h,streams,s,true); \
    bool ok=__real_##NAME(res,x,w,shared,gate,stride,used,inject,parts,gamma,normal,n,h,streams,eps,s,half); \
    if(sink){(void)lie_qual_mr_final(sink,KIND,false,x,w,shared,gate,stride,res,inject,parts,gamma,normal,half,n,used,h,streams,s,ok);}return ok; \
}
DEFERRED(lie_hip_qwen_hc_deferred_f32,const float *,4)
DEFERRED(lie_hip_qwen_hc_deferred_half,const void *,5)
DEFERRED(lie_hip_qwen_hc_moe_f32_half,const float *,3)
#undef DEFERRED
extern bool __real_lie_hip_qwen_hc_moe_f32(float *,const float *,const float *,const float *,const float *,uint32_t,uint32_t,const float *,uint32_t,const float *,float *,uint32_t,uint32_t,uint32_t,float,void *);
bool __wrap_lie_hip_qwen_hc_moe_f32(float *res,const float *x,const float *w,const float *shared,const float *gate,uint32_t stride,uint32_t used,const float *inject,uint32_t parts,const float *gamma,float *normal,uint32_t n,uint32_t h,uint32_t streams,float eps,void *s){
    if(sink)(void)lie_qual_mr_final(sink,2,true,x,w,shared,gate,stride,res,inject,parts,gamma,normal,NULL,n,used,h,streams,s,true);
    bool ok=__real_lie_hip_qwen_hc_moe_f32(res,x,w,shared,gate,stride,used,inject,parts,gamma,normal,n,h,streams,eps,s);
    if(sink){(void)lie_qual_mr_final(sink,2,false,x,w,shared,gate,stride,res,inject,parts,gamma,normal,NULL,n,used,h,streams,s,ok);}return ok;
}
extern bool __real_lie_hip_qwen_hc_moe_f16(float *,const void *,const float *,const float *,const float *,uint32_t,uint32_t,const float *,uint32_t,const float *,void *,void *,uint32_t,uint32_t,uint32_t,float,void *);
bool __wrap_lie_hip_qwen_hc_moe_f16(float *res,const void *x,const float *w,const float *shared,const float *gate,uint32_t stride,uint32_t used,const float *inject,uint32_t parts,const float *gamma,void *half,void *q8,uint32_t n,uint32_t h,uint32_t streams,float eps,void *s){
    if(sink)(void)lie_qual_mr_final(sink,6,true,x,w,shared,gate,stride,res,inject,parts,gamma,NULL,half,n,used,h,streams,s,true);
    bool ok=__real_lie_hip_qwen_hc_moe_f16(res,x,w,shared,gate,stride,used,inject,parts,gamma,half,q8,n,h,streams,eps,s);
    if(sink){(void)lie_qual_mr_final(sink,6,false,x,w,shared,gate,stride,res,inject,parts,gamma,NULL,half,n,used,h,streams,s,ok);}return ok;
}
