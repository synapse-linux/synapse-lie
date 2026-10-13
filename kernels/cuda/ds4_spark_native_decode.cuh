// SPDX-License-Identifier: MIT
// Derived from matrixfede/ds4@31a4f814eb0c1c653d5ca1a3ca9e68ffa6aac29e,
// ds4_qwen4_cuda.cuh: dot, matvec, matvec_rows, matvec_f16_split.
// Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE.
#ifndef LIE_DS4_SPARK_NATIVE_DECODE_CUH
#define LIE_DS4_SPARK_NATIVE_DECODE_CUH
#include "ds4_spark_decode.cuh"
namespace lie_ds4_spark {
template<bool F32>
__device__ __forceinline__ void native_store(void *out,uint64_t at,float v) {
    if constexpr(F32)((float *)out)[at]=v;
    else ((B *)out)[at]=__float2bfloat16_rn(v);
}
// ROWS=1 is upstream dot/matvec, with the same lane traversal and reduction.
// Larger ROWS reuse each weight across token rows as in matvec_rows.
template<unsigned TYPE,unsigned ROWS,bool F32>
__global__ void native_matvec_rows(void *out,const char *w,const B *x,
    unsigned T,unsigned K,unsigned M,uint64_t stride,unsigned xs) {
    const unsigned row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x&31;
    if(row>=M)return;
    float a[ROWS]={};const char *wr=w+(uint64_t)row*stride;
    if(TYPE==1&&!(K%4)&&!((uintptr_t)x&7)&&!(xs%4)&&!((uintptr_t)wr&7)) {
        for(unsigned i=lane*4;i<K;i+=128) {
            const float4 v=value4<1>(wr,i);
            #pragma unroll
            for(unsigned t=0;t<ROWS;t++)if(t<T) {
                const float4 xv=input4(x+(uint64_t)t*xs+i);
                a[t]+=v.x*xv.x;a[t]+=v.y*xv.y;a[t]+=v.z*xv.z;a[t]+=v.w*xv.w;
            }
        }
    } else {
        for(unsigned i=lane;i<K;i+=32) {
            const float v=TYPE==0?((const float *)wr)[i]:__half2float(((const __half *)wr)[i]);
            #pragma unroll
            for(unsigned t=0;t<ROWS;t++)if(t<T)a[t]+=v*__bfloat162float(x[(uint64_t)t*xs+i]);
        }
    }
    #pragma unroll
    for(unsigned t=0;t<ROWS;t++)if(t<T) {
        const float v=sum(a[t]);
        if(!lane)native_store<F32>(out,(uint64_t)t*M+row,v);
    }
}
// Same source split as the retained N4 import, generalized only for stride
// and output loan type so HC-down does not need a temporary F32 output.
template<unsigned ROWS,bool F32>
__global__ void native_f16_split(void *out,const char *w,const B *x,
    unsigned T,unsigned K,unsigned M,uint64_t stride,unsigned xs) {
    const unsigned row=blockIdx.x,warp=threadIdx.x/32,lane=threadIdx.x&31;
    __shared__ float part[8][ROWS];const char *wr=w+(uint64_t)row*stride;
    float a[ROWS]={};
    for(unsigned i=(warp*32+lane)*4;i<K;i+=1024) {
        const float4 v=value4<1>(wr,i);
        #pragma unroll
        for(unsigned t=0;t<ROWS;t++)if(t<T) {
            const float4 xv=input4(x+(uint64_t)t*xs+i);
            a[t]+=v.x*xv.x;a[t]+=v.y*xv.y;a[t]+=v.z*xv.z;a[t]+=v.w*xv.w;
        }
    }
    #pragma unroll
    for(unsigned t=0;t<ROWS;t++)if(t<T) {
        const float v=sum(a[t]);if(!lane)part[warp][t]=v;
    }
    __syncthreads();
    if(threadIdx.x<T) {
        float v=0;
        #pragma unroll
        for(unsigned k=0;k<8;k++)v+=part[k][threadIdx.x];
        native_store<F32>(out,(uint64_t)threadIdx.x*M+row,v);
    }
}
}
#endif
