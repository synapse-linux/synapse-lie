/* SPDX-License-Identifier: MIT */
#include "hc_ffn_trace.h"
#include "lie/hip_qwen_hc.h"
#include "lie/hip_qwen_recurrent.h"
#include "lie/hip_qwen_f16_projection.h"
_Static_assert(sizeof(void *)==8&&sizeof(size_t)==8&&sizeof(uint32_t)==4,"Linux LP64 ABI");
extern uint32_t hipMemcpyDtoHAsync(void *,void *,size_t,void *);
extern uint32_t hipStreamSynchronize(void *);
static _Thread_local lie_qual_ffn_trace *sink;
void lie_qual_ffn_wrap_bind(lie_qual_ffn_trace *p){sink=p;}
uint32_t lie_qual_ffn_hip_copy(void *ctx,void *to,const void *from,size_t n,void *s){
    (void)ctx;return hipMemcpyDtoHAsync(to,(void *)from,n,s);
}
uint32_t lie_qual_ffn_hip_drain(void *ctx,void *s){(void)ctx;return hipStreamSynchronize(s);}
extern bool __real_lie_hip_qwen_gdn(const lie_qwen_gdn_bindings *,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,bool,bool,void *);
bool __wrap_lie_hip_qwen_gdn(const lie_qwen_gdn_bindings *b,uint32_t n,uint32_t kh,
    uint32_t vh,uint32_t d,uint32_t taps,bool split,bool conv,void *s){
    bool ok=__real_lie_hip_qwen_gdn(b,n,kh,vh,d,taps,split,conv,s);
    if(sink)(void)lie_qual_hc_gdn(&sink->anchor,b,n,kh,vh,d,taps,split,conv,s,ok);
    return ok;
}
extern bool __real_lie_hip_qwen_dense_f16(const void *,const void *,float *,size_t,size_t,size_t,void *);
bool __wrap_lie_hip_qwen_dense_f16(const void *w,const void *x,float *y,size_t n,size_t m,size_t k,void *s){
    bool ok=__real_lie_hip_qwen_dense_f16(w,x,y,n,m,k,s);
    if(sink)(void)lie_qual_hc_dense(&sink->anchor,false,x,y,n,m,k,s,ok);
    return ok;
}
extern bool __real_lie_hip_qwen_dense_f16_output_variant(bool,const void *,const void *,float *,size_t,size_t,size_t,void *);
bool __wrap_lie_hip_qwen_dense_f16_output_variant(bool tile,const void *w,const void *x,float *y,size_t n,size_t m,size_t k,void *s){
    bool ok=__real_lie_hip_qwen_dense_f16_output_variant(tile,w,x,y,n,m,k,s);
    if(sink)(void)lie_qual_hc_dense(&sink->anchor,tile,x,y,n,m,k,s,ok);
    return ok;
}
extern bool __real_lie_hip_qwen_hc_combine_f32_half(float *,const float *,const float *,uint32_t,const float *,float *,void *,uint32_t,uint32_t,uint32_t,float,void *);
bool __wrap_lie_hip_qwen_hc_combine_f32_half(float *res,const float *block,const float *inject,
    uint32_t parts,const float *gamma,float *normal,void *half,uint32_t n,uint32_t hidden,
    uint32_t streams,float eps,void *s){
    bool observe=sink&&!sink->anchor.sealed;
    if(observe)(void)lie_qual_hc_before(&sink->anchor,res,block,inject,parts,gamma,normal,half,n,hidden,streams,eps,s);
    bool ok=__real_lie_hip_qwen_hc_combine_f32_half(res,block,inject,parts,gamma,normal,half,n,hidden,streams,eps,s);
    if(observe){
        bool captured=lie_qual_hc_after(&sink->anchor,ok);
        if(captured&&sink->anchor.sealed)(void)lie_qual_ffn_arm(sink,normal,half,s,ok);
    }
    return ok;
}
extern bool __real_lie_hip_qwen_unquantized_f16(const void *,const void *,float *,size_t,size_t,size_t,void *);
bool __wrap_lie_hip_qwen_unquantized_f16(const void *w,const void *x,float *y,size_t n,size_t m,size_t k,void *s){
    bool ok=__real_lie_hip_qwen_unquantized_f16(w,x,y,n,m,k,s);
    if(sink)(void)lie_qual_ffn_down(sink,1,w,x,y,n,m,k,s,ok);
    return ok;
}
extern bool __real_lie_hip_qwen_hc_down_bk256_f16(const void *,const void *,float *,size_t,size_t,size_t,void *);
bool __wrap_lie_hip_qwen_hc_down_bk256_f16(const void *w,const void *x,float *y,size_t n,size_t m,size_t k,void *s){
    bool ok=__real_lie_hip_qwen_hc_down_bk256_f16(w,x,y,n,m,k,s);
    if(sink)(void)lie_qual_ffn_down(sink,2,w,x,y,n,m,k,s,ok);
    return ok;
}
extern bool __real_lie_hip_qwen_silu_scale(float *,float,size_t,void *);
bool __wrap_lie_hip_qwen_silu_scale(float *x,float scale,size_t n,void *s){
    bool ok=__real_lie_hip_qwen_silu_scale(x,scale,n,s);
    if(sink)(void)lie_qual_ffn_silu(sink,x,scale,n,s,ok);
    return ok;
}
extern bool __real_lie_hip_qwen_f16_hc_mix(lie_qwen_f16_projection_kind,const void *,const void *,const void *,const float *,float *,void *,void *,float *,uint32_t,uint32_t,uint32_t,void *);
bool __wrap_lie_hip_qwen_f16_hc_mix(lie_qwen_f16_projection_kind kind,const void *up,const void *low,const void *xn,
    const float *w,float *mixed,void *half,void *q8,float *inject,uint32_t n,uint32_t hidden,uint32_t rank,void *s){
    if(sink)(void)lie_qual_ffn_before(sink,kind,up,low,xn,w,mixed,half,q8,inject,n,hidden,rank,s);
    bool ok=__real_lie_hip_qwen_f16_hc_mix(kind,up,low,xn,w,mixed,half,q8,inject,n,hidden,rank,s);
    if(sink)(void)lie_qual_ffn_after(sink,ok);
    return ok;
}
