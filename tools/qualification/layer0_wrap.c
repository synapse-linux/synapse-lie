/* SPDX-License-Identifier: MIT */
/* Diagnostic-only Linux LP64 HIP C-ABI bridge. The SDK declarations/sizeof
 * checks are retained in R1025 hip-c-abi.json and hip-abi-syntax.json. HIP uses
 * a four-byte status and opaque pointer stream/device address. Only success0
 * is interpreted. These copies execute no CPU or GPU neural arithmetic.
 * Wrappers call the unchanged qualified numerical entry exactly once. */
#include "layer0_trace.h"
#define LIE_QWEN_HC_DOWN_CHAIN_ENABLED 1
#define LIE_QWEN_HC_DOWN_FIXED_SURFACE_ENABLED 1
#include "lie/hip_qwen_token_ops.h"
#include "lie/hip_qwen_activations.h"
#include "lie/hip_qwen_matrix.h"
#include "lie/hip_qwen_hc.h"
#include "lie/hip_qwen_f16_projection.h"
#ifdef LIE_QUAL_HC_PRECISION
#include "hc_precision_probe.h"
static _Thread_local lie_qual_hcp *precision;
void lie_qual_hcp_bind(lie_qual_hcp *p){precision=p;}
#endif

_Static_assert(sizeof(void *)==8 && sizeof(size_t)==8 && sizeof(uint32_t)==4,
               "The qualified diagnostic HIP ABI is Linux LP64");
extern uint32_t hipMemcpyDtoHAsync(void *,void *,size_t,void *);
extern uint32_t hipStreamSynchronize(void *);
static _Thread_local lie_qual_layer0_trace *sink;
void lie_qual_layer0_wrap_bind(lie_qual_layer0_trace *s){sink=s;}
bool lie_qual_layer0_wrap_retire(lie_qual_layer0_trace *s) {
    if(!s)return false;
    if(!s->pending)return true;
    if(hipStreamSynchronize(s->pending_stream)){s->failed=true;return false;}
    s->pending=false;s->pending_stream=NULL;return true;
}
static bool wanted(enum lie_qual_layer0_role role) {
    return sink && sink->active && !sink->seen[role];
}
static bool capture(enum lie_qual_layer0_role role,const float *base,size_t stride,
    void *stream,uint32_t source) {
    if(!wanted(role))return true;
    if(sink->failed||!base||stride<lie_qual_layer0_width(role)||stride>32768) {
        sink->failed=true;return false;
    }
    size_t count=lie_qual_layer0_width(role);
    sink->pending=true;sink->pending_stream=stream;
    uint32_t copied=hipMemcpyDtoHAsync(sink->scratch,(void *)(base+2047*stride),count*sizeof(float),stream);
    /* Even a failed enqueue gets a drain attempt. A failed drain retains the
     * scratch/stream loan for explicit retirement,never a success/free claim. */
    bool drained=lie_qual_layer0_wrap_retire(sink);
    if(copied||!drained) {sink->failed=true;return false;}
#ifdef LIE_QUAL_HC_PRECISION
    if(role==LIE_QUAL_L0_LOW&&!lie_qual_hcp_verify(precision,sink->scratch,count)) {
        sink->failed=true;return false;
    }
    if(role==LIE_QUAL_L0_NORM&&precision&&
       !lie_qual_hcp_normalized(precision,base+2047*stride,stream)) {
        sink->failed=true;return false;
    }
#endif
    return lie_qual_layer0_add(sink,role,sink->scratch,count,source);
}

extern bool __real_lie_hip_qwen_embed(const void *,uint32_t,const int32_t *,float *,uint32_t,uint32_t,uint32_t,void *);
bool __wrap_lie_hip_qwen_embed(const void *w,uint32_t type,const int32_t *tokens,float *out,
    uint32_t rows,uint32_t hidden,uint32_t streams,void *queue) {
    bool ok=__real_lie_hip_qwen_embed(w,type,tokens,out,rows,hidden,streams,queue);
    return ok && (!(rows==2048&&hidden==2560&&streams==4)||capture(LIE_QUAL_L0_EMBED,out,10240,queue,1));
}
extern bool __real_lie_hip_qwen_rms(const float *,const float *,float *,uint32_t,uint32_t,uint32_t,float,void *);
bool __wrap_lie_hip_qwen_rms(const float *x,const float *w,float *out,uint32_t rows,
    uint32_t dim,uint32_t groups,float eps,void *queue) {
    bool ok=__real_lie_hip_qwen_rms(x,w,out,rows,dim,groups,eps,queue);
    return ok && (!(rows==2048&&dim==10240&&groups==4)||capture(LIE_QUAL_L0_NORM,out,10240,queue,2));
}
extern bool __real_lie_hip_qwen_silu_scale(float *,float,size_t,void *);
bool __wrap_lie_hip_qwen_silu_scale(float *x,float scale,size_t count,void *queue) {
    bool ok=__real_lie_hip_qwen_silu_scale(x,scale,count,queue);
    return ok && (!(count==2048u*320&&scale==.25f)||capture(LIE_QUAL_L0_LOW,x,320,queue,3));
}
extern bool __real_lie_hip_qwen_hc_down_fixed_surface(const lie_qwen_hc_down_chain_bindings *,void *);
bool __wrap_lie_hip_qwen_hc_down_fixed_surface(const lie_qwen_hc_down_chain_bindings *b,void *queue) {
    bool ok=__real_lie_hip_qwen_hc_down_fixed_surface(b,queue);
    return ok && (!(b&&b->rows==2048&&b->m==320&&b->k==10240&&b->streams==4)||
        capture(LIE_QUAL_L0_LOW,b->activated,320,queue,4));
}
extern bool __real_lie_hip_qwen_hc_down_silu_half(const lie_qwen_hc_down_chain_bindings *,void *);
bool __wrap_lie_hip_qwen_hc_down_silu_half(const lie_qwen_hc_down_chain_bindings *b,void *queue) {
    bool ok=__real_lie_hip_qwen_hc_down_silu_half(b,queue);
    return ok && (!(b&&b->rows==2048&&b->m==320&&b->k==10240&&b->streams==4)||
        capture(LIE_QUAL_L0_LOW,b->activated,320,queue,5));
}
extern bool __real_lie_hip_qwen_hc_mix(const float *,const float *,const float *,float *,float *,uint32_t,uint32_t,uint32_t,void *);
bool __wrap_lie_hip_qwen_hc_mix(const float *xn,const float *gate,const float *w,float *mixed,float *inject,
    uint32_t rows,uint32_t hidden,uint32_t streams,void *queue) {
    bool ok=__real_lie_hip_qwen_hc_mix(xn,gate,w,mixed,inject,rows,hidden,streams,queue);
    return ok && (!(rows==2048&&hidden==2560&&streams==4)||capture(LIE_QUAL_L0_MIX,mixed,2560,queue,6));
}
extern bool __real_lie_hip_qwen_hc_mix_vec4(const float *,const float *,const float *,float *,float *,uint32_t,uint32_t,uint32_t,void *);
bool __wrap_lie_hip_qwen_hc_mix_vec4(const float *xn,const float *gate,const float *w,float *mixed,float *inject,
    uint32_t rows,uint32_t hidden,uint32_t streams,void *queue) {
    bool ok=__real_lie_hip_qwen_hc_mix_vec4(xn,gate,w,mixed,inject,rows,hidden,streams,queue);
    return ok && (!(rows==2048&&hidden==2560&&streams==4)||capture(LIE_QUAL_L0_MIX,mixed,2560,queue,7));
}
extern bool __real_lie_hip_qwen_f16_hc_mix(lie_qwen_f16_projection_kind,const void *,const void *,const void *,const float *,float *,void *,void *,float *,uint32_t,uint32_t,uint32_t,void *);
bool __wrap_lie_hip_qwen_f16_hc_mix(lie_qwen_f16_projection_kind kind,const void *up,const void *lo,const void *xn,
    const float *w,float *mixed,void *half,void *q8,float *inject,uint32_t rows,uint32_t hidden,uint32_t rank,void *queue) {
    bool ok=__real_lie_hip_qwen_f16_hc_mix(kind,up,lo,xn,w,mixed,half,q8,inject,rows,hidden,rank,queue);
    return ok && (!(rows==2048&&hidden==2560&&rank==320)||capture(LIE_QUAL_L0_MIX,mixed,2560,queue,8));
}
extern bool __real_lie_hip_qwen_hc_mix_parallel(const lie_qwen_hmp_binding *,void *);
bool __wrap_lie_hip_qwen_hc_mix_parallel(const lie_qwen_hmp_binding *b,void *queue) {
    bool ok=__real_lie_hip_qwen_hc_mix_parallel(b,queue);
    return ok && (!(b&&b->rows==2048)||capture(LIE_QUAL_L0_MIX,b->span[LIE_QWEN_HMP_MIX].data,2560,queue,9));
}
#ifdef LIE_QUAL_HC_PRECISION
extern bool __real_lie_hip_qwen_unquantized_f16(const void *,const void *,float *,size_t,size_t,size_t,void *);
bool __wrap_lie_hip_qwen_unquantized_f16(const void *w,const void *x,float *y,size_t n,size_t m,size_t k,void *s){
    bool ok=__real_lie_hip_qwen_unquantized_f16(w,x,y,n,m,k,s);
    return ok&&lie_qual_hcp_matrix(precision,w,x,y,n,m,k,s,30);
}
extern bool __real_lie_hip_qwen_hc_down_bk256_f16(const void *,const void *,float *,size_t,size_t,size_t,void *);
bool __wrap_lie_hip_qwen_hc_down_bk256_f16(const void *w,const void *x,float *y,size_t n,size_t m,size_t k,void *s){
    bool ok=__real_lie_hip_qwen_hc_down_bk256_f16(w,x,y,n,m,k,s);
    return ok&&lie_qual_hcp_matrix(precision,w,x,y,n,m,k,s,31);
}
extern lie_status __real_lie_matrix_runtime_execute(lie_matrix_runtime *,const lie_matrix_plan *,const void *,const void *,float *,lie_error *);
lie_status __wrap_lie_matrix_runtime_execute(lie_matrix_runtime *r,const lie_matrix_plan *plan,
    const void *w,const void *x,float *y,lie_error *e){
    lie_status rc=__real_lie_matrix_runtime_execute(r,plan,w,x,y,e);
    if(!rc&&precision&&plan&&plan->storage==1&&plan->m==320&&plan->n==2048&&plan->k==10240&&
       !lie_qual_hcp_matrix(precision,w,x,y,plan->n,plan->m,plan->k,precision->stream,32))
        rc=LIE_BACKEND_FAILED;
    return rc;
}
#endif
