/* SPDX-License-Identifier: MIT */
/* Original GGUF Q8_0 -> transient F16 -> library GEMM. Kyojin's prefill
 * reconstruction schedule is adapted here without its EXL3 representation.
 * All storage comes from the C17-owned per-batch workspace. */
#include "qwen_dense_internal.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <cstdint>

namespace glm53_q8_recon {
struct Q8Block { __half scale; int8_t codes[32]; };
static_assert(sizeof(Q8Block)==34,"Original GGUF Q8_0 block must be 34 bytes");

__global__ void unpack_weights(__half *out,const Q8Block *blocks,size_t count) {
    size_t block=(size_t)blockIdx.x*32+(threadIdx.x>>3);
    if(block>=count)return;
    unsigned lane=threadIdx.x&7;
    const Q8Block *src=blocks+block;
    uint32_t word;
    __builtin_memcpy(&word,src->codes+lane*4,4);
    float scale=__half2float(src->scale);
    float a=scale*(float)(int8_t)(word&255u);
    float b=scale*(float)(int8_t)((word>>8)&255u);
    float c=scale*(float)(int8_t)((word>>16)&255u);
    float d=scale*(float)(int8_t)((word>>24)&255u);
    __half2 *dst=reinterpret_cast<__half2 *>(out+block*32+lane*4);
    dst[0]=__floats2half2_rn(a,b);
    dst[1]=__floats2half2_rn(c,d);
}
__global__ void narrow_input(__half *out,const float *input,size_t quartets,
    uint32_t columns,uint32_t pitch) {
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=quartets)return;
    float4 value=reinterpret_cast<const float4 *>(input)[i];
    unsigned shift=columns==4096?10u:11u;
    size_t row=i>>shift,col=i&(((size_t)1<<shift)-1);
    __half2 *dst=reinterpret_cast<__half2 *>(out+row*pitch+col*4);
    dst[0]=__floats2half2_rn(value.x,value.y);
    dst[1]=__floats2half2_rn(value.z,value.w);
}
__global__ void widen_output(float *out,const __half *input,size_t quartets) {
    size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=quartets)return;
    const __half2 *src=reinterpret_cast<const __half2 *>(input)+i*2;
    float2 a=__half22float2(src[0]),b=__half22float2(src[1]);
    reinterpret_cast<float4 *>(out)[i]=make_float4(a.x,a.y,b.x,b.y);
}
}

extern "C" int lie_glm53_q8_recon_hgemm_launch(void *opaque,void *blas_opaque,
    const lie_glm53_q8_recon_plan *plan,const float *input,
    const void *weights,float *out,void *workspace) {
    lie_glm53_q8_recon_plan p;
    if(!opaque || !blas_opaque || !plan || !input || !weights || !out || !workspace ||
       lie_glm53_q8_recon_plan_make(plan->columns,plan->rows,plan->tokens,&p,nullptr)!=LIE_OK)
        return -1;
    auto stream=static_cast<hipStream_t>(opaque);
    auto handle=static_cast<hipblasHandle_t>(blas_opaque);
    auto *base=static_cast<unsigned char *>(workspace);
    auto *w=reinterpret_cast<__half *>(base+p.weights_offset);
    auto *x=reinterpret_cast<__half *>(base+p.input_offset);
    auto *y=reinterpret_cast<__half *>(base+p.output_offset);
    size_t blocks=(size_t)p.columns*p.rows/32;
    hipLaunchKernelGGL(glm53_q8_recon::unpack_weights,dim3((blocks+31)/32),
        dim3(256),0,stream,w,static_cast<const glm53_q8_recon::Q8Block *>(weights),blocks);
    if(hipGetLastError()!=hipSuccess)return -2;
    size_t input_quartets=(size_t)p.tokens*p.columns/4;
    hipLaunchKernelGGL(glm53_q8_recon::narrow_input,dim3((input_quartets+255)/256),
        dim3(256),0,stream,x,input,input_quartets,p.columns,p.input_pitch);
    if(hipGetLastError()!=hipSuccess)return -3;
    float alpha=1.0f,beta=0.0f;
    if(hipblasGemmEx(handle,HIPBLAS_OP_T,HIPBLAS_OP_N,int(p.rows),int(p.tokens),
         int(p.columns),&alpha,w,HIP_R_16F,int(p.columns),x,HIP_R_16F,
         int(p.input_pitch),&beta,y,HIP_R_16F,int(p.rows),
         HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT)!=HIPBLAS_STATUS_SUCCESS)
        return -4;
    size_t output_quartets=(size_t)p.tokens*p.rows/4;
    hipLaunchKernelGGL(glm53_q8_recon::widen_output,dim3((output_quartets+255)/256),
        dim3(256),0,stream,out,y,output_quartets);
    return hipGetLastError()==hipSuccess?0:-5;
}
