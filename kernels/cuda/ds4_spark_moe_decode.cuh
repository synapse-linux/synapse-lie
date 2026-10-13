// SPDX-License-Identifier: MIT
// Direct decode execution structure from matrixfede/ds4@31a4f814,
// ds4_qwen4_cuda.cuh::moe_mv / value4. Copyright (c) 2026 The ds4.c authors.
// Retain third_party/ds4-spark-top5/LICENSE. Adaptations: BF16 activation loans,
// lossless SP02 addressing, LIE's SwiGLU precision and sticky route faults.
#pragma once
#include "ds4_spark_decode.cuh"
#include "qwen4exp_iq2xxs_grid.cuh"

namespace lie_ds4_spark {

__device__ __forceinline__ unsigned load32(const uint8_t *p) {
    if (!((uintptr_t)p&3u)) return *(const unsigned *)p;
    const uint16_t *s=(const uint16_t *)p;
    return (unsigned)s[0]|((unsigned)s[1]<<16u);
}

// Decode the same four consecutive source weights as upstream. Only their
// address changes when SP02's lossless pair/down sidecar replaces raw blocks.
template<bool IQ2,bool PACKED>
__device__ __forceinline__ float4 expert_value4(
    const uint8_t *raw,const uint8_t *packed,unsigned row,unsigned i,
    unsigned physical_k,unsigned matrix,const uint64_t *grid,const uint8_t *signs) {
    const unsigned j=i%256u,blocks=physical_k/256u;
    float4 out;float *v=(float *)&out;
    if constexpr (IQ2) {
        const uint8_t *scale,*payload;
        if constexpr (PACKED) {
            const uint8_t *tile=packed+((uint64_t)(row/32u)*blocks+i/256u)*4224u;
            scale=tile+(matrix*32u+row%32u)*2u;
            payload=tile+128u+((j/32u*2u+matrix)*32u+row%32u)*8u;
        } else {
            scale=raw+((uint64_t)row*blocks+i/256u)*66u;
            payload=scale+2u+(j/32u)*8u;
        }
        const unsigned sub=(j%32u)/8u;
        const unsigned ids=load32(payload),ss=load32(payload+4u);
        const uint64_t code=grid[(ids>>(8u*sub))&255u];
        const unsigned sign=signs[(ss>>(7u*sub))&127u];
        const float d=__half2float(*(const __half *)scale)*(.5f+(ss>>28u))*.25f;
        const unsigned offset=j&7u;
        const unsigned bits=(((sign>>offset)&15u)*0x00204081u)&0x01010101u;
        const unsigned qs=(((unsigned)(code>>(8u*offset)))^(bits*255u))+bits;
        #pragma unroll
        for(unsigned k=0;k<4u;++k)v[k]=d*(float)(int8_t)(qs>>(8u*k));
    } else {
        unsigned sc,mn,qs,shift;float d,dm;
        if constexpr (PACKED) {
            const uint8_t *tile=packed+((uint64_t)(row/32u)*blocks+i/256u)*2688u;
            const uint8_t *plane=tile+128u+(j/16u)*160u;
            const unsigned s=plane[row%32u];sc=s&15u;mn=s>>4u;
            d=__half2float(*(const __half *)(tile+(row%32u)*4u));
            dm=__half2float(*(const __half *)(tile+(row%32u)*4u+2u));
            qs=load32(plane+32u+(row%32u)*4u);shift=2u*(j%16u);
        } else {
            const uint8_t *b=raw+((uint64_t)row*blocks+i/256u)*84u;
            const unsigned s=b[j/16u];sc=s&15u;mn=s>>4u;
            d=__half2float(*(const __half *)(b+80u));
            dm=__half2float(*(const __half *)(b+82u));
            qs=load32(b+16u+(j/128u)*32u+j%32u);shift=2u*((j%128u)/32u);
        }
        const float scale=d*sc,offset=dm*mn;
        #pragma unroll
        for(unsigned k=0;k<4u;++k)
            v[k]=scale*((qs>>((PACKED?2u:8u)*k+shift))&3u)-offset;
    }
    return out;
}

__device__ __forceinline__ float4 activation4(const B *x,unsigned i,unsigned k) {
    if(i+4u<=k&&!((uintptr_t)(x+i)&7u))return input4(x+i);
    return make_float4(i<k?__bfloat162float(x[i]):0.f,
        i+1u<k?__bfloat162float(x[i+1u]):0.f,
        i+2u<k?__bfloat162float(x[i+2u]):0.f,
        i+3u<k?__bfloat162float(x[i+3u]):0.f);
}

// Match the existing prefill operand boundary before the source dot traversal.
// Decode still consumes the original dequantized float values.
template<bool PREFILL>
__device__ __forceinline__ float4 phase_weights(float4 v) {
    if constexpr(PREFILL)return make_float4(rounded(v.x),rounded(v.y),rounded(v.z),rounded(v.w));
    return v;
}

// Upstream moe_mv: four independent output warps, route slots in grid.y,
// tokens in grid.z; shared IQ2 code/sign tables, four-value routed loads and
// source XOR reduction. The optional shared Q8 slot uses upstream's scalar
// Q8 dot traversal in the same launch. All arithmetic still executes on CUDA.
template<bool IQ2,bool GATE,bool PACKED,bool SHARED,bool PREFILL=false>
__global__ void moe_mv(void *out,const B *x,const int32_t *selected,
    const uint8_t *w0,const uint8_t *w1,const uint8_t *packed,
    const uint8_t *sh0,const uint8_t *sh1,
    unsigned NE,unsigned NS,unsigned K,unsigned M,unsigned physical_k,
    unsigned input_stride,unsigned shared_id,unsigned per_route,unsigned output_bf16,
    float limit,unsigned *status,const int32_t *counts) {
    const unsigned row=blockIdx.x*4u+threadIdx.x/32u,slot=blockIdx.y,t=blockIdx.z;
    if(counts&&__ldg(counts+2)) {
        if(!threadIdx.x)atomicOr(status,1u);
        return;
    }
    __shared__ uint64_t grid_table[IQ2?256:1];
    __shared__ uint8_t sign_table[IQ2?128:1];
    if constexpr (IQ2) {
        for(unsigned i=threadIdx.x;i<256u;i+=blockDim.x)
            grid_table[i]=lie_qwen4exp_iq2xxs_grid[i];
        for(unsigned i=threadIdx.x;i<128u;i+=blockDim.x)
            sign_table[i]=(uint8_t)(i^((__popc(i)&1u)<<7u));
        __syncthreads();
    }
    if(row>=M)return;
    const unsigned lane=threadIdx.x&31u;
    const uint64_t pair=(uint64_t)t*NS+slot;
    const int e=selected[pair];
    const bool shared=shared_id&&e==(int)shared_id;
    const B *xt=x+(per_route?pair:t)*input_stride;
    float a=0.f,b=0.f;
    if(shared) {
        if constexpr(SHARED) {
            const uint64_t srb=(uint64_t)(K/32u)*34u;
            for(unsigned i=lane;i<K;i+=32u) {
                const float xv=__bfloat162float(xt[i]);
                const float wa=value<8>((const char *)sh0+row*srb,i);
                a+=(PREFILL?rounded(wa):wa)*xv;
                if constexpr(GATE) {
                    const float wb=value<8>((const char *)sh1+row*srb,i);
                    b+=(PREFILL?rounded(wb):wb)*xv;
                }
            }
            a=sum(a);if constexpr(GATE)b=sum(b);
        }
    } else if(e>=0&&(unsigned)e<NE) {
        const uint64_t rb=(uint64_t)(physical_k/256u)*(IQ2?66u:84u);
        const uint64_t off=(uint64_t)(unsigned)e*M*rb;
        const uint8_t *pw=PACKED?packed+(uint64_t)(unsigned)e*(M/32u)*
            (physical_k/256u)*(IQ2?4224u:2688u):nullptr;
        for(unsigned i=lane*4u;i<K;i+=128u) {
            const float4 xv=activation4(xt,i,K);
            const float4 av=phase_weights<PREFILL>(expert_value4<IQ2,PACKED>(PACKED?nullptr:w0+off,
                pw,row,i,physical_k,0u,grid_table,sign_table));
            a+=av.x*xv.x;a+=av.y*xv.y;a+=av.z*xv.z;a+=av.w*xv.w;
            if constexpr(GATE) {
                const float4 bv=phase_weights<PREFILL>(expert_value4<IQ2,PACKED>(PACKED?nullptr:w1+off,
                    pw,row,i,physical_k,1u,grid_table,sign_table));
                b+=bv.x*xv.x;b+=bv.y*xv.y;b+=bv.z*xv.z;b+=bv.w*xv.w;
            }
        }
        a=sum(a);if constexpr(GATE)b=sum(b);
    } else if(!lane)atomicOr(status,1u);
    if(!lane) {
        if constexpr(GATE)a=swiglu(a,b,limit);
        if(GATE||output_bf16)((B *)out)[pair*M+row]=__float2bfloat16_rn(a);
        else ((float *)out)[pair*M+row]=a;
    }
}
}
