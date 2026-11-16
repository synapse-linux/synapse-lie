/* SPDX-License-Identifier: MIT */
/* Same Linux LP64 HIP transfer ABI already checked by the R1025 layer0 bridge.
 * The native numerical entry is called exactly once before observation.
 * Binding exists only in the private diagnostic executable, never the server.
 * Preserve the native return: the fused SSM caller falls back on false. A
 * diagnostic fault must not cause a second numerical projection. The client
 * checks sticky capture failure after the complete first prefill. */
#include "ssm_projection_trace.h"
#include "lie/hip_qwen_f16_projection.h"
_Static_assert(sizeof(void *)==8&&sizeof(size_t)==8&&sizeof(uint32_t)==4,
               "The qualified transfer ABI is Linux LP64");
extern uint32_t hipMemcpyDtoHAsync(void *,void *,size_t,void *);
extern uint32_t hipStreamSynchronize(void *);
static _Thread_local lie_qual_ssm_projection *sink;
void lie_qual_ssm_wrap_bind(lie_qual_ssm_projection *p){sink=p;}
uint32_t lie_qual_ssm_hip_copy(void *context,void *to,const void *from,size_t n,void *s) {
    (void)context;return hipMemcpyDtoHAsync(to,(void *)from,n,s);
}
uint32_t lie_qual_ssm_hip_drain(void *context,void *s) {
    (void)context;return hipStreamSynchronize(s);
}
extern bool __real_lie_hip_qwen_f16_ssm_variant(bool,const void *,const void *,
    const float *,const float *,float *,float *,uint32_t,uint32_t,uint32_t,
    uint32_t,uint32_t,void *);
bool __wrap_lie_hip_qwen_f16_ssm_variant(bool tile,const void *w,const void *x,
    const float *conv,const float *history,float *raw,float *convolved,
    uint32_t n,uint32_t m,uint32_t k,uint32_t channels,uint32_t taps,void *stream) {
    bool ok=__real_lie_hip_qwen_f16_ssm_variant(tile,w,x,conv,history,raw,convolved,
        n,m,k,channels,taps,stream);
    if(ok&&sink)(void)lie_qual_ssm_capture(sink,tile,w,x,conv,raw,convolved,
        n,m,k,channels,taps,stream);
    return ok;
}
extern bool __real_lie_hip_qwen_f16_hc_mix(lie_qwen_f16_projection_kind,
    const void *,const void *,const void *,const float *,float *,void *,void *,
    float *,uint32_t,uint32_t,uint32_t,void *);
bool __wrap_lie_hip_qwen_f16_hc_mix(lie_qwen_f16_projection_kind kind,
    const void *up,const void *lo,const void *xn,const float *inject_w,
    float *mixed,void *half,void *q8,float *inject,uint32_t rows,uint32_t hidden,
    uint32_t rank,void *stream) {
    bool ok=__real_lie_hip_qwen_f16_hc_mix(kind,up,lo,xn,inject_w,mixed,half,q8,
        inject,rows,hidden,rank,stream);
    if(ok&&sink)(void)lie_qual_ssm_mixed(sink,mixed,half,rows,hidden,stream);
    return ok;
}
