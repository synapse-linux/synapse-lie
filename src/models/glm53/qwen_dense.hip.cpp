/* SPDX-License-Identifier: MIT */
/* Private selected Qwen Q8 matrix numerics. The C17 caller owns all state. */
#include "qwen_dense_internal.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>
#include <type_traits>
namespace glm53_qwen_dense {
__device__ __forceinline__ float SiluF(float x) {
    return x/(1.0F+__expf(-x));
}
#include "layout.inc"
#include "w8a8_port.hip.inc"
#include "q8_short_rows.hip.inc"
#include "f16-fragments.inc"
#include "q8-halves.inc"
#include "qwen_dense_body.hip.inc"
__global__ void narrow(const float *x,__half *out,size_t count) {
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<count)out[i]=__float2half_rn(x[i]);
}
static hipError_t prepare(hipStream_t stream,const lie_glm53_dense_plan &p,
    const float *x,void *scratch) {
    if(p.mode==LIE_GLM53_DENSE_F16) {
        size_t values=size_t(p.tokens)*p.columns;
        hipLaunchKernelGGL(narrow,dim3((values+255)/256),dim3(256),0,stream,
            x,static_cast<__half *>(scratch),values);
    } else {
        const size_t blocks=size_t(p.tokens)*(p.columns/32);
        if(size_t(p.tokens)*p.columns>=4096)
            hipLaunchKernelGGL(QuantizeQ8TiledVec4Kernel,dim3((blocks+31)/32),
                dim3(256),0,stream,x,scratch,p.tokens,p.columns);
        else hipLaunchKernelGGL(QuantizeQ8TiledKernel,dim3((blocks+7)/8),
                dim3(256),0,stream,x,scratch,p.tokens,p.columns);
    }
    return hipGetLastError();
}
static hipError_t project(hipStream_t stream,const lie_glm53_dense_plan &p,
    const void *w,const void *scratch,float *out) {
    const size_t n=p.tokens,m=p.rows,k=p.columns;
#if LIE_GLM53_Q8_SHORT_ROWS
    if(p.mode==LIE_GLM53_DENSE_I8 && n>=2 && n<=3 && m>=128) {
        if(n==2)hipLaunchKernelGGL((Q8ShortRowsKernel<2>),dim3(m),dim3(32),0,
            stream,w,scratch,out,m,k);
        else hipLaunchKernelGGL((Q8ShortRowsKernel<3>),dim3(m),dim3(32),0,
            stream,w,scratch,out,m,k);
        return hipGetLastError();
    }
#endif
    if(p.mode==LIE_GLM53_DENSE_F16) {
        auto *x=static_cast<const __half *>(scratch);
        if(n>=96)
            hipLaunchKernelGGL((DenseF16GEMMKernel<256,128,1,4,2>),
                dim3((n+127)/128,(m+255)/256),dim3(256),0,stream,w,x,out,n,m,k);
        else hipLaunchKernelGGL((DenseF16GEMMKernel<128,64,4,4,2>),
                dim3((n+63)/64,(m+127)/128),dim3(256),0,stream,w,x,out,n,m,k);
    }
#if LIE_GLM53_Q8_WIDE_I8_BK4
    else if(n>=96 && k==16384 && m==4096) {
        hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<128,128,4,4,2>),
            dim3((n+127)/128,(m+127)/128),dim3(256),0,stream,w,scratch,out,n,m,k);
    }
#endif
    else if(p.mode==LIE_GLM53_DENSE_I8_BK4) {
#if LIE_GLM53_Q8_BK4_BN64
        // Reuse the already compiled original-Q8_0/Q8_1 BN64 numerical body
        // for the two reached BK4 prefill matrices. This halves per-CTA
        // accumulator/LDS footprints while doubling token-grid ownership.
        hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<128,64,4,4,2>),
            dim3((n+63)/64,(m+127)/128),dim3(256),0,stream,w,scratch,out,n,m,k);
#elif LIE_GLM53_Q8_BK4_WAVE24
        // The two exact prefill shapes share their Q8_0 and Q8_1 LDS stage
        // across two row waves and four token waves. The K32 dot and scale
        // accumulation order for each output element is unchanged.
        hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<128,128,4,2,4>),
            dim3((n+127)/128,(m+127)/128),dim3(256),0,stream,w,scratch,out,n,m,k);
#elif LIE_GLM53_Q8_BK4_BN256_WAVE16
        // The packed input has only ceil(n/16) tiles. A partial 256-token
        // tail must use the existing tile; the wide CTA stages all 16 tiles.
        if (n % 256 == 0)
            hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<128,256,4,4,4>),
                dim3(n/256,(m+127)/128),dim3(512),0,stream,w,scratch,out,n,m,k);
        else
            hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<128,128,4,4,2>),
                dim3((n+127)/128,(m+127)/128),dim3(256),0,stream,w,scratch,out,n,m,k);
#elif LIE_GLM53_Q8_BK4_WAVE16
        // Four row waves x four token waves retain the 128x128 tile while
        // assigning half as many output fragments to each wave.
        hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<128,128,4,4,4>),
            dim3((n+127)/128,(m+127)/128),dim3(512),0,stream,w,scratch,out,n,m,k);
#else
        hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<128,128,4,4,2>),
            dim3((n+127)/128,(m+127)/128),dim3(256),0,stream,w,scratch,out,n,m,k);
#endif
    }
    else if(m<=512 && n>=96) {
        hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<64,128,4,2,4>),
            dim3((n+127)/128,(m+63)/64),dim3(256),0,stream,w,scratch,out,n,m,k);
    } else if(n>=96) {
        hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<128,128,2,4,2>),
            dim3((n+127)/128,(m+127)/128),dim3(256),0,stream,w,scratch,out,n,m,k);
    } else {
        hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<128,64,4,4,2>),
            dim3((n+63)/64,(m+127)/128),dim3(256),0,stream,w,scratch,out,n,m,k);
    }
    return hipGetLastError();
}
static hipError_t project_kda_half(hipStream_t stream,
    const lie_glm53_dense_plan &p,const void *w,const void *scratch,__half *out) {
    // The chunked KDA Q/K/V projections are original Q8_0 4096x8192.
    // Preserve the selected BK4 numerical body and narrow only its store.
    if(p.columns!=4096 || p.rows!=8192 || p.tokens<512 ||
       p.mode!=LIE_GLM53_DENSE_I8_BK4)
        return hipErrorInvalidValue;
#if LIE_GLM53_Q8_BK4_BN64
    hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<128,64,4,4,2,false,true>),
        dim3((p.tokens+63)/64,(p.rows+127)/128),dim3(256),0,stream,
        w,scratch,out,p.tokens,p.rows,p.columns);
#elif LIE_GLM53_Q8_BK4_WAVE24
    hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<128,128,4,2,4,false,true>),
        dim3((p.tokens+127)/128,(p.rows+127)/128),dim3(256),0,stream,
        w,scratch,out,p.tokens,p.rows,p.columns);
#elif LIE_GLM53_Q8_BK4_BN256_WAVE16
    if (p.tokens % 256 == 0)
        hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<128,256,4,4,4,false,true>),
            dim3(p.tokens/256,(p.rows+127)/128),dim3(512),0,stream,
            w,scratch,out,p.tokens,p.rows,p.columns);
    else
        hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<128,128,4,4,2,false,true>),
            dim3((p.tokens+127)/128,(p.rows+127)/128),dim3(256),0,stream,
            w,scratch,out,p.tokens,p.rows,p.columns);
#elif LIE_GLM53_Q8_BK4_WAVE16
    hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<128,128,4,4,4,false,true>),
        dim3((p.tokens+127)/128,(p.rows+127)/128),dim3(512),0,stream,
        w,scratch,out,p.tokens,p.rows,p.columns);
#else
    hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<128,128,4,4,2,false,true>),
        dim3((p.tokens+127)/128,(p.rows+127)/128),dim3(256),0,stream,
        w,scratch,out,p.tokens,p.rows,p.columns);
#endif
    return hipGetLastError();
}
}
extern "C" int lie_glm53_qwen_dense_launch(void *opaque,const lie_glm53_dense_plan *plan,
    const float *input,void *scratch,const void *const *weights,float *const *outputs,
    uint32_t count) {
    lie_glm53_dense_plan p;
    if(!opaque || !plan || !input || !scratch || !weights || !outputs || !count || count>2 ||
       lie_glm53_dense_plan_make(plan->columns,plan->rows,plan->tokens,&p,nullptr)!=LIE_OK)
        return int(hipErrorInvalidValue);
    for(uint32_t i=0;i<count;++i)if(!weights[i] || !outputs[i])return int(hipErrorInvalidValue);
    auto stream=static_cast<hipStream_t>(opaque);
    hipError_t rc=glm53_qwen_dense::prepare(stream,p,input,scratch);
    for(uint32_t i=0;rc==hipSuccess && i<count;++i)
        rc=glm53_qwen_dense::project(stream,p,weights[i],scratch,outputs[i]);
    return int(rc);
}
extern "C" int lie_glm53_qwen_dense_kda_half(void *opaque,
    const lie_glm53_dense_plan *plan,const float *input,void *scratch,
    const void *const *weights,void *const *outputs,uint32_t count) {
    lie_glm53_dense_plan p;
    if(!opaque || !plan || !input || !scratch || !weights || !outputs ||
       !count || count>2 ||
       lie_glm53_dense_plan_make(plan->columns,plan->rows,plan->tokens,&p,nullptr)!=LIE_OK ||
       p.columns!=4096 || p.rows!=8192 || p.tokens<512 ||
       p.mode!=LIE_GLM53_DENSE_I8_BK4)
        return int(hipErrorInvalidValue);
    for(uint32_t i=0;i<count;++i)
        if(!weights[i] || !outputs[i])return int(hipErrorInvalidValue);
    auto stream=static_cast<hipStream_t>(opaque);
    hipError_t rc=glm53_qwen_dense::prepare(stream,p,input,scratch);
    for(uint32_t i=0;rc==hipSuccess && i<count;++i)
        rc=glm53_qwen_dense::project_kda_half(stream,p,weights[i],scratch,
            static_cast<__half *>(outputs[i]));
    return int(rc);
}
extern "C" int lie_glm53_qwen_dense_project_prepared(void *opaque,
    const lie_glm53_dense_plan *plan,const void *packed,const void *weights,
    float *out) {
    lie_glm53_dense_plan p;
    if(!opaque || !plan || !packed || !weights || !out ||
       lie_glm53_dense_plan_make(plan->columns,plan->rows,plan->tokens,&p,nullptr)!=LIE_OK ||
       p.mode==LIE_GLM53_DENSE_F16)
        return int(hipErrorInvalidValue);
    return int(glm53_qwen_dense::project(static_cast<hipStream_t>(opaque),p,
        weights,packed,out));
}
