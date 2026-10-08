/* SPDX-License-Identifier: MIT */
/* Private selected Qwen numerics; C17 owns buffers, state and phase policy. */
#include "mha_internal.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>
namespace glm53_qwen_mha {
__device__ __forceinline__ float SigmoidF(float x) {
    return 1.0F/(1.0F+__expf(-x));
}
#include "f16-fragments.inc"
#include "f16-load.inc"
#include "q8-halves.inc"
#include "qwen_mha_projection.hip.inc"
#include "qwen_mha_attention.hip.inc"

/* K_B is stored as [64][512][256], for query absorption. Dense keys need
 * its transpose [64][256][512]. Coalesced reads and writes meet in LDS;
 * only this transient half view is transposed, never the original weights. */
__global__ void expand_k_q8(const unsigned char *weights,__half *out) {
    __shared__ __half tile[32][40];
    unsigned tid=threadIdx.x,head=blockIdx.z,j0=blockIdx.y*32,d0=blockIdx.x*32;
    for(unsigned i=tid;i<1024;i+=256) {
        unsigned j=i/32,d=i%32;
        const unsigned char *b=weights+((size_t(head)*512+j0+j)*8+d0/32)*34;
        __half scale=__builtin_bit_cast(__half,*reinterpret_cast<const uint16_t *>(b));
        int code=static_cast<int8_t>(b[2+d]);
        tile[j][d]=__float2half_rn(__half2float(scale)*float(code));
    }
    __syncthreads();
    for(unsigned i=tid;i<1024;i+=256) {
        unsigned d=i/32,j=i%32;
        out[((size_t(head)*256+d0+d)*512)+j0+j]=tile[j][d];
    }
}
__global__ void expand_v_q8(const unsigned char *weights,__half *out) {
    size_t i=size_t(blockIdx.x)*256+threadIdx.x;
    if(i>=size_t(64)*256*512/32)return;
    const unsigned char *b=weights+i*34;
    __half2 scale=__half2half2(__builtin_bit_cast(__half,*reinterpret_cast<const uint16_t *>(b)));
    const __half2 magic=__floats2half2_rn(-1152.0F,-1152.0F),zero=__floats2half2_rn(0,0);
    for(unsigned j=0;j<8;++j) {
        uint32_t codes;__builtin_memcpy(&codes,b+2+j*4,4);
        __half2 lo,hi;CodesToHalves(codes^0x80808080u,magic,scale,zero,lo,hi);
        reinterpret_cast<__half2 *>(out+i*32)[j*2]=lo;
        reinterpret_cast<__half2 *>(out+i*32)[j*2+1]=hi;
    }
}
__global__ void narrow_kv(const float *x,__half *out,size_t count) {
    size_t i=size_t(blockIdx.x)*256+threadIdx.x;
    if(i<count)out[i]=__float2half_rn(x[i]);
}
static hipError_t expand(hipStream_t stream,const lie_glm53_mha_plan &p,
    const void *weights,const __half *latent,__half *half_weights,float *projection,
    __half *cache,bool transpose) {
    if(transpose)hipLaunchKernelGGL(expand_k_q8,dim3(8,16,64),dim3(256),0,stream,
        static_cast<const unsigned char *>(weights),half_weights);
    else hipLaunchKernelGGL(expand_v_q8,dim3(1024),dim3(256),0,stream,
        static_cast<const unsigned char *>(weights),half_weights);
    hipError_t rc=hipGetLastError();if(rc!=hipSuccess)return rc;
    if(p.prefix>=96)
        hipLaunchKernelGGL((MhaProjectionKernel<256,128,1,4,2>),
            dim3((p.prefix+127)/128,64),dim3(256),0,stream,
            half_weights,latent,projection,p.prefix,16384,512);
    else hipLaunchKernelGGL((MhaProjectionKernel<128,64,4,4,2>),
            dim3((p.prefix+63)/64,128),dim3(256),0,stream,
            half_weights,latent,projection,p.prefix,16384,512);
    rc=hipGetLastError();if(rc!=hipSuccess)return rc;
    const size_t count=size_t(p.prefix)*16384;
    hipLaunchKernelGGL(narrow_kv,dim3((count+255)/256),dim3(256),0,stream,
        projection,cache,count);
    return hipGetLastError();
}
}
extern "C" int lie_glm53_qwen_mha_launch(void *opaque,const lie_glm53_mha_plan *plan,
    const float *q,const void *latent,const void *wk,const void *wv,
    void *expanded_k,void *expanded_v,void *workspace,float *out) {
    lie_glm53_mha_plan p;
    if(!opaque || !plan || !q || !latent || !wk || !wv || !expanded_k || !expanded_v ||
       !workspace || !out || lie_glm53_mha_plan_make(plan->position,plan->tokens,&p,nullptr)!=LIE_OK)
        return int(hipErrorInvalidValue);
    auto stream=static_cast<hipStream_t>(opaque);
    auto *half_weights=static_cast<__half *>(workspace);
    auto *projection=reinterpret_cast<float *>(static_cast<unsigned char *>(workspace)+p.projection_offset);
    auto *k=static_cast<__half *>(expanded_k),*v=static_cast<__half *>(expanded_v);
    auto *lat=static_cast<const __half *>(latent);
    hipError_t rc=glm53_qwen_mha::expand(stream,p,wk,lat,half_weights,projection,k,true);
    if(rc==hipSuccess)rc=glm53_qwen_mha::expand(stream,p,wv,lat,half_weights,projection,v,false);
    if(rc!=hipSuccess)return int(rc);
    hipLaunchKernelGGL((glm53_qwen_mha::FlashDenseAttentionKernel<32,16,false>),
        dim3((p.tokens+31)/32,64),dim3(256),0,stream,
        q,nullptr,k,v,nullptr,0,out,p.position,p.tokens,0);
    return int(hipGetLastError());
}
