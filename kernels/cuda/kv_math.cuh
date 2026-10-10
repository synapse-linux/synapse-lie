// SPDX-License-Identifier: MIT AND Apache-2.0
// Numerical transform/quantizer translated from TensorFold kvquant.py at
// 191188075bca56a7c71074a79375eb4c1cb22e1c.
// Copyright (c) 2026 TensorFold contributors; third_party/TensorFold-LICENSE.
// Shared scale and four-bit quantization follow v0.6.1 kvquant.py at
// 17c73e189f5e6a5304cda7ea37f086f9c49b4788;
// retain third_party/tensorfold-v061-path/{LICENSE,NOTICE}.
// Native CUDA register/warp mapping and guards are LIE-owned.
#ifndef LIE_CUDA_KV_MATH_CUH
#define LIE_CUDA_KV_MATH_CUH
#include <cuda_runtime.h>
#include <cuda_fp16.h>
namespace lie_kv {
/* Four contiguous dimensions per lane; each eight-lane group holds H32.
 * Every lane in the warp must participate. Bit zero butterfly first. */
__device__ __forceinline__ void h32(float (&x)[4]) {
    float a[4]={__fadd_rn(x[0],x[1]),__fsub_rn(x[0],x[1]),__fadd_rn(x[2],x[3]),__fsub_rn(x[2],x[3])};
    x[0]=__fadd_rn(a[0],a[2]);x[1]=__fadd_rn(a[1],a[3]);x[2]=__fsub_rn(a[0],a[2]);x[3]=__fsub_rn(a[1],a[3]);
#pragma unroll
    for (unsigned bit=1;bit<=4;bit*=2) {
#pragma unroll
        for (unsigned i=0;i<4;++i) { float other=__shfl_xor_sync(0xffffffffu,x[i],bit,8);x[i]=threadIdx.x&bit?__fsub_rn(other,x[i]):__fadd_rn(x[i],other); }
    }
#pragma unroll
    for (unsigned i=0;i<4;++i) x[i]=__fmul_rn(x[i],0.17677669529663688110f);
}
__device__ __forceinline__ float quant_scale(float (&x)[4],float &inv,bool &bad) {
    h32(x);float peak=0;
#pragma unroll
    for (unsigned i=0;i<4;++i) { bad|=!isfinite(x[i]);peak=fmaxf(peak,fabsf(x[i])); }
    for (unsigned bit=4;bit;bit/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,bit,8));
    float scale=__fadd_rn(peak,1e-10f);inv=__fdiv_rn(1.0f,scale);return scale;
}
__device__ __forceinline__ __half quant8(float (&x)[4],signed char (&code)[4],bool &bad) {
    float inv;const float scale=quant_scale(x,inv,bad);
#pragma unroll
    for (unsigned i=0;i<4;++i) {
        float q=__fadd_rn(floorf(__fmul_rn(__fmul_rn(x[i],inv),128.0f)),128.0f);
        code[i]=(signed char)(fminf(fmaxf(q,0.0f),255.0f)-128.0f);
    }
    return __float2half_rn(scale);
}
__device__ __forceinline__ __half quant4(float (&x)[4],unsigned char (&packed)[2],bool &bad) {
    float inv;const float scale=quant_scale(x,inv,bad);unsigned code[4];
#pragma unroll
    for(unsigned i=0;i<4;++i) {
        float q=__fadd_rn(floorf(__fmul_rn(__fmul_rn(x[i],inv),8.0f)),8.0f);
        code[i]=(unsigned)fminf(fmaxf(q,0.0f),15.0f);
    }
    // Original (M,16,2) split: the even element occupies the low nibble.
#pragma unroll
    for(unsigned i=0;i<2;++i)packed[i]=(unsigned char)(code[2*i]|(code[2*i+1]<<4));
    return __float2half_rn(scale);
}
}
#endif
