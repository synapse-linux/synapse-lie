// SPDX-License-Identifier: MIT
// Private CUDA transport/packing for complete adjacent BF16/F32 producers.
// Copyright (c) 2026 Synapse contributors. Caller owns extents and masks;
// the scalar fallback preserves two-byte BF16 and four-byte F32 loans.
#ifndef LIE_CUDA_BF16_VECTOR_CUH
#define LIE_CUDA_BF16_VECTOR_CUH
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
namespace lie_bf16_vector {
using B=__nv_bfloat16;
__device__ __forceinline__ unsigned load2(const B *p) {
    if(!((uintptr_t)p&3u)) {
        unsigned v;asm volatile("ld.global.b32 %0,[%1];":"=r"(v):"l"(p):"memory");return v;
    }
    return (unsigned)__bfloat16_as_ushort(p[0])|((unsigned)__bfloat16_as_ushort(p[1])<<16);
}
__device__ __forceinline__ B element(unsigned v,unsigned i) {
    return __ushort_as_bfloat16((unsigned short)(v>>((i&1u)*16)));
}
__device__ __forceinline__ float component(unsigned v,unsigned i) {
    return __bfloat162float(element(v,i));
}
__device__ __forceinline__ uint2 load4(const B *p) {
    if(!((uintptr_t)p&7u)) {
        uint2 v;asm volatile("ld.global.v2.b32 {%0,%1},[%2];"
            :"=r"(v.x),"=r"(v.y):"l"(p):"memory");return v;
    }
    if(!((uintptr_t)p&3u)) {
        const unsigned *w=(const unsigned*)p;return make_uint2(w[0],w[1]);
    }
    return make_uint2((unsigned)__bfloat16_as_ushort(p[0])|((unsigned)__bfloat16_as_ushort(p[1])<<16),
        (unsigned)__bfloat16_as_ushort(p[2])|((unsigned)__bfloat16_as_ushort(p[3])<<16));
}
// Private complete shared producer: caller guarantees eight-byte alignment
// and publishes/retires its full four-channel extent with CTA barriers.
__device__ __forceinline__ uint2 load_shared4(const B *p) {
    uint2 v;unsigned at=(unsigned)__cvta_generic_to_shared(p);
    asm volatile("ld.shared.v2.b32 {%0,%1},[%2];"
        :"=r"(v.x),"=r"(v.y):"r"(at):"memory");return v;
}
__device__ __forceinline__ uint4 load8(const B *p) {
    if(!((uintptr_t)p&15u)) {
        uint4 v;asm volatile("ld.global.v4.b32 {%0,%1,%2,%3},[%4];"
            :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p):"memory");return v;
    }
    uint2 a=load4(p),b=load4(p+4);return make_uint4(a.x,a.y,b.x,b.y);
}
__device__ __forceinline__ B element(uint2 v,unsigned i) {
    unsigned w=i<2?v.x:v.y;
    return __ushort_as_bfloat16((unsigned short)(w>>((i&1u)*16)));
}
__device__ __forceinline__ float component(uint2 v,unsigned i) {return __bfloat162float(element(v,i));}
__device__ __forceinline__ float component(uint4 v,unsigned i) {
    unsigned w=i<2?v.x:i<4?v.y:i<6?v.z:v.w;
    return __bfloat162float(__ushort_as_bfloat16((unsigned short)(w>>((i&1u)*16))));
}
__device__ __forceinline__ float4 load_float4(const float *p) {
    if(!((uintptr_t)p&15u)) {
        uint4 v;asm volatile("ld.global.v4.b32 {%0,%1,%2,%3},[%4];"
            :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p):"memory");
        return make_float4(__uint_as_float(v.x),__uint_as_float(v.y),__uint_as_float(v.z),__uint_as_float(v.w));
    }
    return make_float4(p[0],p[1],p[2],p[3]);
}
// Complete shared F32 producer; the caller owns sixteen-byte alignment and
// waits/publishes its asynchronous source extent before this register read.
__device__ __forceinline__ float4 load_shared_float4(const float *p) {
    uint4 v;const unsigned at=(unsigned)__cvta_generic_to_shared(p);
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3},[%4];"
        :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(at):"memory");
    return make_float4(__uint_as_float(v.x),__uint_as_float(v.y),__uint_as_float(v.z),__uint_as_float(v.w));
}
__device__ __forceinline__ float component(float4 v,unsigned i) {return i==0?v.x:i==1?v.y:i==2?v.z:v.w;}
__device__ __forceinline__ unsigned pack_pair(float a,float b) {
    unsigned v;asm("cvt.rn.bf16x2.f32 %0,%2,%1;":"=r"(v):"f"(a),"f"(b));return v;
}
// Multiply already-rounded BF16 pairs at the BF16 result boundary. The
// selected TensorFold PLE dot uses mul.bf16x2 before its FP32 reduction.
__device__ __forceinline__ unsigned multiply_pair(unsigned a,unsigned b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned product;
    asm volatile("mul.bf16x2 %0,%1,%2;":"=r"(product):"r"(a),"r"(b));
    return product;
#else
    return pack_pair(__fmul_rn(component(a,0),component(b,0)),
                     __fmul_rn(component(a,1),component(b,1)));
#endif
}
__device__ __forceinline__ unsigned add_pair(unsigned a,unsigned b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned sum;
    asm volatile("add.bf16x2 %0,%1,%2;":"=r"(sum):"r"(a),"r"(b));
    return sum;
#else
    return pack_pair(__fadd_rn(component(a,0),component(b,0)),
                     __fadd_rn(component(a,1),component(b,1)));
#endif
}
// Preserve the source's two F32 multiplies before its BF16 boundary. SM100+
// carries adjacent channels in one register; earlier targets keep the same
// ordered scalar operations and paired final conversion.
__device__ __forceinline__ unsigned scale_round_pair(float a,float b,float inv,float wa,float wb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    unsigned packed;
    asm volatile("{.reg .b64 x,w,s; .reg .b32 lo,hi; mov.b64 x,{%1,%2};\n"
        "mov.b64 w,{%4,%5}; mov.b64 s,{%3,%3}; mul.f32x2 x,x,s;\n"
        "mul.f32x2 x,x,w; mov.b64 {lo,hi},x; cvt.rn.bf16x2.f32 %0,hi,lo;}"
        :"=r"(packed):"f"(a),"f"(b),"f"(inv),"f"(wa),"f"(wb));
    return packed;
#else
    return pack_pair(__fmul_rn(__fmul_rn(a,inv),wa),
                     __fmul_rn(__fmul_rn(b,inv),wb));
#endif
}
__device__ __forceinline__ uint2 pack4(const float (&v)[4]) {
    return make_uint2(pack_pair(v[0],v[1]),pack_pair(v[2],v[3]));
}
// Transport already rounded BF16 values without a second cvt instruction.
__device__ __forceinline__ uint2 pack4(const B (&v)[4]) {
    return make_uint2((unsigned)__bfloat16_as_ushort(v[0])|((unsigned)__bfloat16_as_ushort(v[1])<<16),
        (unsigned)__bfloat16_as_ushort(v[2])|((unsigned)__bfloat16_as_ushort(v[3])<<16));
}
__device__ __forceinline__ unsigned pack2(B a,B b) {
    return (unsigned)__bfloat16_as_ushort(a)|((unsigned)__bfloat16_as_ushort(b)<<16);
}
__device__ __forceinline__ void store2(B *p,unsigned v) {
    if(!((uintptr_t)p&3u))asm volatile("st.global.b32 [%0],%1;"::"l"(p),"r"(v):"memory");
    else {p[0]=element(v,0);p[1]=element(v,1);}
}
// Shared destinations are caller-aligned complete pairs/vectors; caller
// publishes and retires the complete extent with its existing CTA barriers.
__device__ __forceinline__ void store_shared2(B *p,unsigned v) {
    unsigned at=(unsigned)__cvta_generic_to_shared(p);
    asm volatile("st.shared.b32 [%0],%1;"::"r"(at),"r"(v):"memory");
}
__device__ __forceinline__ void store_shared4(B *p,uint2 v) {
    unsigned at=(unsigned)__cvta_generic_to_shared(p);
    asm volatile("st.shared.v2.b32 [%0],{%1,%2};"::"r"(at),"r"(v.x),"r"(v.y):"memory");
}
__device__ __forceinline__ void store4(B *p,uint2 v) {
    if(!((uintptr_t)p&7u)) {
        asm volatile("st.global.v2.b32 [%0],{%1,%2};"::"l"(p),"r"(v.x),"r"(v.y):"memory");
    } else if(!((uintptr_t)p&3u)) {unsigned *w=(unsigned*)p;w[0]=v.x;w[1]=v.y;}
    else {
        p[0]=__ushort_as_bfloat16((unsigned short)v.x);p[1]=__ushort_as_bfloat16((unsigned short)(v.x>>16));
        p[2]=__ushort_as_bfloat16((unsigned short)v.y);p[3]=__ushort_as_bfloat16((unsigned short)(v.y>>16));
    }
}
__device__ __forceinline__ void store8(B *p,uint4 v) {
    if(!((uintptr_t)p&15u)) {
        asm volatile("st.global.v4.b32 [%0],{%1,%2,%3,%4};"
            ::"l"(p),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory");
    } else {store4(p,make_uint2(v.x,v.y));store4(p+4,make_uint2(v.z,v.w));}
}
}
#endif
