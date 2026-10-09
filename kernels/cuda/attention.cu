// SPDX-License-Identifier: MIT AND Apache-2.0
// Current storage/multi chunk and merge mapping follows frozen TensorFold
// 17c73e189f5e6a5304cda7ea37f086f9c49b4788;
// retain third_party/tensorfold-v061-path/{LICENSE,NOTICE}. Prior MIT body below.
// Numerical algorithm translated from TensorFold attention.py/glue.py at
// 191188075bca56a7c71074a79375eb4c1cb22e1c (MIT).
// Copyright (c) 2026 TensorFold contributors; third_party/TensorFold-LICENSE.
// CUDA mapping, C ABI, validation and fault propagation are LIE-owned.
// Shared matrix instructions and complete input fragments follow retained
// original attention TTGIR/PTX; docs/CUDA-ATTENTION-MATRIX-SOURCE.md records
// exact scope and deferred SDK/numerical/resource acceptance.
#include "lie/cuda_attention.h"
#include "attn_multi_tables.cuh"
#include "kv_math.cuh"
#include "triton_f32.cuh"
#include <cuda_bf16.h>
#include <math_constants.h>
#include <cstdio>
namespace {
using bf16=__nv_bfloat16;
__device__ __forceinline__ float exponential(float x) {
    return lie_triton_f32::exp(x);
}
__device__ __forceinline__ float divide(float x,float y) { return lie_triton_f32::divide(x,y); }
__device__ __forceinline__ void normalize_h32(float (&x)[4],float l) {
    // Softmax denominator is normal and in [1,2051]. The captured reference
    // assembler fuses div.full's reciprocal multiply into H32's bit0 stage.
    float inv;asm("rcp.approx.f32 %0,%1;":"=f"(inv):"f"(l));
    float b=__fmul_rn(x[1],inv),d=__fmul_rn(x[3],inv);
    float a[4]={__fmaf_rn(x[0],inv,b),__fmaf_rn(x[0],inv,-b),__fmaf_rn(x[2],inv,d),__fmaf_rn(x[2],inv,-d)};
    x[0]=__fadd_rn(a[0],a[2]);x[1]=__fadd_rn(a[1],a[3]);x[2]=__fsub_rn(a[0],a[2]);x[3]=__fsub_rn(a[1],a[3]);
#pragma unroll
    for (unsigned bit=1;bit<=4;bit*=2) {
#pragma unroll
        for (unsigned i=0;i<4;++i) { float other=__shfl_xor_sync(0xffffffffu,x[i],bit,8);x[i]=threadIdx.x&bit?__fsub_rn(other,x[i]):__fadd_rn(x[i],other); }
    }
#pragma unroll
    for (unsigned i=0;i<4;++i) x[i]=__fmul_rn(x[i],0.17677669529663688110f);
}
__device__ __forceinline__ unsigned pair(bf16 a,bf16 b) { return (unsigned)__bfloat16_as_ushort(a)|((unsigned)__bfloat16_as_ushort(b)<<16); }
__device__ __forceinline__ unsigned probability_pair(float lo,float hi) {
    unsigned v;asm("cvt.rn.bf16x2.f32 %0,%2,%1;":"=r"(v):"f"(lo),"f"(hi));return v;
}
// Legacy BF16 packs even/odd K pairs in its kWidth4 MMA order, then
// distribute rows across shared-memory banks. Folding row bit 3 also spreads
// the transposed V reads (four key rows per lane group). This is a bijection
// within each row. Current BF16 uses the plain branch; KV8 uses kv8_index.
template<unsigned width,bool plain=false> __device__ __forceinline__ unsigned tile_index(unsigned row,unsigned col) {
    if constexpr(plain)return row*width+(col^((row&7u)<<3));
    unsigned packed=(col&~31u)|((col&28u)>>1)|((col&2u)<<3)|(col&1u);
    return row*width+(packed^(((row^(row>>3))&7u)<<3));
}
template<unsigned width,bool plain=false> __device__ __forceinline__ unsigned tile_pair(const bf16 *tile,unsigned row,unsigned col) {
    return *(const unsigned *)(tile+tile_index<width,plain>(row,col));
}
// Original matrix loads. The plain BF16 storage/multi layout is vec8,
// perPhase1/maxPhase8; legacy BF16 retains its packed kWidth4 sector order.
// KV8 uses its original vec16 shared layout and vector A reads below.
__device__ __forceinline__ uint4 matrix_load(const bf16 *p) {
    unsigned address=(unsigned)__cvta_generic_to_shared(p);uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
        :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(address):"memory");
    return v;
}
template<unsigned width,bool plain>
__device__ __forceinline__ uint4 matrix_a(const bf16 *p,unsigned step) {
    unsigned lane=threadIdx.x&31u;
    unsigned k=plain?step:(step/32)*32+(step%32)/8;
    unsigned col=k+(lane/16)*(plain?8:16);
    return matrix_load(p+tile_index<width,plain>(lane%16,col));
}
__device__ __forceinline__ uint4 matrix_v(const bf16 *p,unsigned step,unsigned col) {
    unsigned lane=threadIdx.x&31u,address=(unsigned)__cvta_generic_to_shared(
        p+tile_index<256,true>(step+lane,col));uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
        :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(address):"memory");
    return v;
}
__device__ __forceinline__ void matrix_p(bf16 *p,float (&s)[2][4]) {
    unsigned lane=threadIdx.x&31u,warp=threadIdx.x/32;
    unsigned address=(unsigned)__cvta_generic_to_shared(
        p+tile_index<64,true>(lane%16,warp*8+(lane/16)*32));
    unsigned a=probability_pair(s[0][0],s[0][1]);
    unsigned b=probability_pair(s[0][2],s[0][3]);
    unsigned c=probability_pair(s[1][0],s[1][1]);
    unsigned d=probability_pair(s[1][2],s[1][3]);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0],{%1,%2,%3,%4};"
        ::"r"(address),"r"(a),"r"(b),"r"(c),"r"(d):"memory");
}
__device__ __forceinline__ void mma(float (&d)[4],unsigned a0,unsigned a1,unsigned a2,unsigned a3,unsigned b0,unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
__global__ void plan(lie_cuda_attention_args a) {
    unsigned r=blockIdx.x,t=threadIdx.x,flag=0;int p=*(const int*)a.position.data;
    if (p<0 || (uint64_t)(unsigned)p+a.rows>a.context) flag|=LIE_ATTENTION_POSITION;
    if (*(const unsigned*)a.prep_status.data || ((const unsigned*)a.selection_status.data)[r]) flag|=LIE_ATTENTION_UPSTREAM;
    if (!flag) {
        unsigned end=(unsigned)p+r+1,sp=end/4>512,n=sp?2048+end%4:end;
        if (((const int*)a.counts.data)[r]!=(int)n || ((const int*)a.sparse.data)[r]!=(int)sp) flag|=LIE_ATTENTION_SELECTION;
        if (sp && !flag) {
            const int *id=(const int*)a.ids.data+(size_t)r*2052;
            for (unsigned i=t;i<n;i+=blockDim.x) {
                int v=id[i];bool invalid=v<0 || (unsigned)v>=end;
                if (i<2048) invalid|=v%4!=(int)(i%4) || (unsigned)v>=end-end%4;
                else invalid|=(unsigned)v!=end-end%4+i-2048;
                if (i) invalid|=v<=id[i-1] || (i%4 && (int64_t)v!=(int64_t)id[i-1]+1);
                if (invalid) flag|=LIE_ATTENTION_SELECTION;
            }
        }
    }
    // Non-selection errors are uniform. The only distributed flag is selection.
    if (__syncthreads_or((flag&LIE_ATTENTION_SELECTION)!=0)) flag|=LIE_ATTENTION_SELECTION;
    if (!t) {
        ((unsigned*)a.plan_status.data)[r]=flag;((unsigned*)a.chunk_status.data)[r]=0;
        if (flag) atomicOr((unsigned*)a.status.data,flag);
    }
}
__device__ __forceinline__ bool fault(lie_cuda_attention_args a,bool bad) {
    if (!__syncthreads_or(bad)) return false;
    if (!threadIdx.x) { atomicOr((unsigned*)a.chunk_status.data+blockIdx.x,(unsigned)LIE_ATTENTION_NUMERIC);atomicOr((unsigned*)a.status.data,(unsigned)LIE_ATTENTION_NUMERIC); }
    return true;
}
// Public spans require only four-byte alignment. Use wide reads when possible,
// retaining the same contract for callers borrowing an offset cache view.
__device__ __forceinline__ uint4 load16(const void *p) {
    if (!((uintptr_t)p&15u)) return *(const uint4 *)p;
    const unsigned *v=(const unsigned *)p;return make_uint4(v[0],v[1],v[2],v[3]);
}
__device__ __forceinline__ void shared_store16(bf16 *p,uint4 v) {
    unsigned address=(unsigned)__cvta_generic_to_shared(p);
    asm volatile("st.shared.v4.b32 [%0],{%1,%2,%3,%4};"
        ::"r"(address),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory");
}
__device__ __forceinline__ bool finite_words(uint4 v) {
    unsigned words[4]={v.x,v.y,v.z,v.w};bool finite=true;
#pragma unroll
    for(unsigned i=0;i<4;++i)finite&=
        isfinite(__bfloat162float(__ushort_as_bfloat16((unsigned short)words[i]))) &
        isfinite(__bfloat162float(__ushort_as_bfloat16((unsigned short)(words[i]>>16))));
    return finite;
}
// Current original BF16 global producer: each lane loads eight channels in
// rows warp+4*i, keeping all sixteen vectors before the shared conversion.
__device__ __forceinline__ void bf16_cache_rows(uint4 (&v)[16],lie_cuda_span data,
        const int *ids,unsigned hk,unsigned base,unsigned n,bool sparse,bool &bad) {
    unsigned lane=threadIdx.x&31u,warp=threadIdx.x/32;
#pragma unroll
    for(unsigned i=0;i<16;++i) {
        unsigned key=base+warp+i*4;uint4 x=make_uint4(0,0,0,0);
        if(key<n) {
            unsigned token=sparse?ids[key]:key;
            x=load16((const bf16*)data.data+((size_t)token*2+hk)*256+lane*8);
            bad|=!finite_words(x);
        }
        v[i]=x;
    }
}
__device__ __forceinline__ void bf16_cache_shared(bf16 *tile,uint4 (&v)[16]) {
    unsigned lane=threadIdx.x&31u,warp=threadIdx.x/32;
#pragma unroll
    for(unsigned sector=0;sector<2;++sector)
#pragma unroll
        for(unsigned row=0;row<8;++row) {
            unsigned i=row*2+sector;
            shared_store16(tile+tile_index<256,true>(warp+i*4,lane*8),v[i]);
        }
}
// BF16 convert_layout lowers to two N32 shared exchanges and eight x4 loads
// each, not direct register conversion. These byte-sector addresses reproduce
// retained _chunks_multi.ptx's r236..r243 stores and r34..r41 matrix inputs.
__device__ __forceinline__ void bf16_k_fragments(bf16 *tile,uint4 (&v)[16],uint2 (&out)[16][2]) {
    unsigned t=threadIdx.x;
    unsigned write=(((t<<6)&7680u)|((t&7u)<<4))^((t&96u)>>1);
    unsigned read=((t&7u)<<11)|((((t&7u)<<4)|((t&96u)<<2))^((t<<1)&48u));
    unsigned char *bytes=(unsigned char*)tile;
#pragma unroll
    for(unsigned pass=0;pass<2;++pass) {
#pragma unroll
        for(unsigned sector=0;sector<2;++sector)
#pragma unroll
            for(unsigned row=0;row<4;++row) {
                unsigned at=(sector?(write^64u)+8192u:write)+row*128;
                shared_store16((bf16*)(bytes+at),v[pass*8+row*2+sector]);
            }
        __syncthreads();
#pragma unroll
        for(unsigned sector=0;sector<2;++sector)
#pragma unroll
            for(unsigned quarter=0;quarter<4;++quarter) {
                uint4 b=matrix_load((const bf16*)(bytes+(read^(sector*64))+quarter*512));
                unsigned step=quarter*4+sector*2;
                out[step][pass]=make_uint2(b.x,b.y);
                out[step+1][pass]=make_uint2(b.z,b.w);
            }
        if(!pass)__syncthreads();
    }
    // The caller's V admission barrier retires the final K reads before reuse.
}
// KV8 follows the retained original raw-code/scale convert_layout pipeline.
// BF16 dequantization happens in the final MMA register layout; the raw shared
// arena retires before probability storage reuses it. Numerical provenance and
// all deferred acceptance gates are in docs/CUDA-ATTENTION-MATRIX-SOURCE.md.
template<unsigned width> __device__ __forceinline__ unsigned kv8_index(unsigned row,unsigned col) {
    return row*width+(col^((row&3u)<<4));
}
__device__ __forceinline__ uint2 load8(const void *p) {
    if(!((uintptr_t)p&7u))return *(const uint2*)p;
    const unsigned *v=(const unsigned*)p;return make_uint2(v[0],v[1]);
}
__device__ __forceinline__ uint2 shared_load8(const void *p) {
    unsigned address=(unsigned)__cvta_generic_to_shared(p);uint2 v;
    asm volatile("ld.shared.v2.b32 {%0,%1},[%2];":"=r"(v.x),"=r"(v.y):"r"(address):"memory");return v;
}
__device__ __forceinline__ uint4 shared_load16(const void *p) {
    unsigned address=(unsigned)__cvta_generic_to_shared(p);uint4 v;
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3},[%4];"
        :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(address):"memory");return v;
}
__device__ __forceinline__ unsigned shared_load4(const void *p) {
    unsigned address=(unsigned)__cvta_generic_to_shared(p),v;
    asm volatile("ld.shared.b32 %0,[%1];":"=r"(v):"r"(address):"memory");return v;
}
__device__ __forceinline__ void shared_scale4(void *p,uint2 v) {
    unsigned address=(unsigned)__cvta_generic_to_shared(p);
    asm volatile("st.shared.v4.b16 [%0],{%1,%2,%3,%4};"::"r"(address),
        "h"((unsigned short)v.x),"h"((unsigned short)(v.x>>16)),
        "h"((unsigned short)v.y),"h"((unsigned short)(v.y>>16)):"memory");
}
__device__ __forceinline__ void shared_bytes4(void *p,unsigned v) {
    unsigned address=(unsigned)__cvta_generic_to_shared(p);
    asm volatile("st.shared.v4.b8 [%0],{%1,%2,%3,%4};"::"r"(address),
        "h"((unsigned short)(v&255u)),"h"((unsigned short)((v>>8)&255u)),
        "h"((unsigned short)((v>>16)&255u)),"h"((unsigned short)(v>>24)):"memory");
}
__device__ __forceinline__ void shared_scale_matrix(void *p,unsigned v) {
    unsigned address=(unsigned)__cvta_generic_to_shared(p);
    asm volatile("stmatrix.sync.aligned.m8n8.x1.shared.b16 [%0],{%1};"
        ::"r"(address),"r"(v):"memory");
}
__device__ __forceinline__ float scale_half(unsigned v,unsigned high) {
    return __half2float(__ushort_as_half((unsigned short)(v>>(high*16))));
}
__device__ __forceinline__ unsigned word4(uint4 v,unsigned i) {
    return i==0?v.x:i==1?v.y:i==2?v.z:v.w;
}
template<bool PACKED4=false>
__device__ __forceinline__ unsigned dequant_pair(int a,int b,float sa,float sb) {
    // Both scale planes have passed the block-wide finite/nonnegative check
    // before this conversion. int8 codes give |code+0.5|<=127.5 and finite
    // FP16 scales are <=65504: even the pre-/128 product is <2^24. Both F32
    // multiplies and the BF16 rounding therefore remain finite. Rechecking
    // every expanded pair adds no fault coverage to the validated operands.
    // Four-bit unsigned codes use (q-7.5)*scale/8, with an even smaller bound.
    float fa=(float)a,fb=(float)b;unsigned v;
    if constexpr(PACKED4) {
        asm volatile("{.reg .b64 x,s,m; .reg .b32 lo,hi;\n"
            "mov.b64 x,{%1,%2}; mov.b64 m,{0f40F00000,0f40F00000};\n"
            "sub.f32x2 x,x,m; mov.b64 s,{%3,%4}; mul.f32x2 x,x,s;\n"
            "mov.b64 m,{0f3E000000,0f3E000000}; mul.f32x2 x,x,m;\n"
            "mov.b64 {lo,hi},x; cvt.rn.bf16x2.f32 %0,hi,lo;}"
            :"=r"(v):"f"(fa),"f"(fb),"f"(sa),"f"(sb));
    } else {
    asm volatile("{.reg .b64 x,s,m; .reg .b32 lo,hi;\n"
        "mov.b64 x,{%1,%2}; mov.b64 m,{0f3F000000,0f3F000000};\n"
        "add.f32x2 x,x,m; mov.b64 s,{%3,%4}; mul.f32x2 x,x,s;\n"
        "mov.b64 m,{0f3C000000,0f3C000000}; mul.f32x2 x,x,m;\n"
        "mov.b64 {lo,hi},x; cvt.rn.bf16x2.f32 %0,hi,lo;}"
        :"=r"(v):"f"(fa),"f"(fb),"f"(sa),"f"(sb));
    }
    return v;
}
__device__ __forceinline__ int code_byte(unsigned word,unsigned byte) {
    return (int)(word<<(24-byte*8))>>24;
}
__device__ __forceinline__ uint2 kv8_scale_input(lie_cuda_span scales,const int *ids,
        unsigned hk,unsigned base,unsigned n,bool sparse,bool &bad) {
    unsigned key=base+threadIdx.x/2;uint2 v=make_uint2(0,0);
    if(key<n) {
        unsigned token=sparse?ids[key]:key;
        v=load8((const __half*)scales.data+((size_t)token*2+hk)*8+(threadIdx.x&1u)*4);
#pragma unroll
        for(unsigned i=0;i<4;++i) {
            float s=scale_half(i<2?v.x:v.y,i&1u);bad|=!isfinite(s) | (s<0);
        }
    }
    return v;
}
__device__ __forceinline__ unsigned unpack_nibbles4(unsigned x) {
    // Original low-nibble-first join; transport four unsigned q values in
    // byte lanes for the shared transpose. This does not requantize the cache.
    return (x&15u)|((x&240u)<<4)|((x&3840u)<<8)|((x&61440u)<<12);
}
template<bool PACKED4>
__device__ __forceinline__ void quantized_code_inputs(uint4 (&v)[8],lie_cuda_span codes,
        const int *ids,unsigned hk,unsigned base,unsigned n,bool sparse) {
#pragma unroll
    for(unsigned i=0;i<8;++i) {
        unsigned key=base+threadIdx.x/16+i*8;uint4 x=make_uint4(0,0,0,0);
        if(key<n) {
            unsigned token=sparse?ids[key]:key;
            if constexpr(PACKED4) {
                uint2 packed=load8((const unsigned char*)codes.data+((size_t)token*2+hk)*128+(threadIdx.x&15u)*8);
                x=make_uint4(unpack_nibbles4(packed.x),unpack_nibbles4(packed.x>>16),
                             unpack_nibbles4(packed.y),unpack_nibbles4(packed.y>>16));
            } else x=load16((const signed char*)codes.data+((size_t)token*2+hk)*256+(threadIdx.x&15u)*16);
        }
        v[i]=x;
    }
}
template<bool PACKED4>
__device__ __forceinline__ bool quantized_operands(lie_cuda_attention_args a,bf16 *tile,
        unsigned hk,unsigned base,unsigned n,bool sparse,bool query_bad,
        uint2 (&k)[16][2],uint2 (&v)[4][8]) {
    unsigned t=threadIdx.x,u=t&3u;unsigned char *bytes=(unsigned char*)tile;
    const int *ids=(const int*)a.ids.data+(size_t)blockIdx.x*2052;bool bad=query_bad;
    // The original tile reads both scale planes before dequantization. Admit
    // both together so a valid tile needs only one collective fault check.
    uint2 sc=kv8_scale_input(a.k_scales,ids,hk,base,n,sparse,bad);
    uint2 vsc=kv8_scale_input(a.v_scales,ids,hk,base,n,sparse,bad);
    if(fault(a,bad))return true;
    shared_scale4(bytes+t*8,sc);__syncthreads();
    uint4 ks[2]={shared_load16(bytes+((t<<2)&496u)),shared_load16(bytes+((t<<2)&496u)+512)};
    uint4 vs[2][8];
#pragma unroll
    for(unsigned pass=0;pass<2;++pass) {
        shared_scale_matrix(bytes+((((t<<2)&384u)|(t<<4))&496u),pass?vsc.y:vsc.x);
        __syncthreads();
#pragma unroll
        for(unsigned i=0;i<8;++i)vs[pass][i]=shared_load16(bytes+u*32+(i/2)*128+(i%2)*16);
        if(!pass)__syncthreads();
    }
    uint4 input[8],kc[2][4];quantized_code_inputs<PACKED4>(input,a.k,ids,hk,base,n,sparse);
    __syncthreads();
    unsigned write=(((t<<6)&7680u)|((t&7u)<<4))^(t&112u);
    unsigned read=((t&7u)<<10)|((((t&7u)<<4)|((t&96u)<<2))^((t<<1)&48u));
#pragma unroll
    for(unsigned pass=0;pass<2;++pass) {
#pragma unroll
        for(unsigned i=0;i<4;++i)shared_store16((bf16*)(bytes+write+i*128),input[pass*4+i]);
        __syncthreads();
#pragma unroll
        for(unsigned sector=0;sector<2;++sector)
#pragma unroll
            for(unsigned half=0;half<2;++half)
                kc[pass][sector*2+half]=matrix_load((const bf16*)(bytes+(read^(sector*64))+half*512));
        if(!pass)__syncthreads();
    }
    quantized_code_inputs<PACKED4>(input,a.v,ids,hk,base,n,sparse);__syncthreads();
    write=((((t&16u)?544u:0u)|((t<<1)&28u))^((t&64u)>>1))|((t&1u)<<6)|((t&32u)<<2);
#pragma unroll
    for(unsigned parity=0;parity<2;++parity)
#pragma unroll
        for(unsigned low=0;low<8;++low)
#pragma unroll
            for(unsigned high=0;high<2;++high) {
                unsigned col=low+high*8,packed=0;
#pragma unroll
                for(unsigned row=0;row<4;++row)
                    packed|=((word4(input[parity+row*2],col/4)>>(col%4*8))&255u)<<(row*8);
                shared_bytes4(bytes+(write^(parity*64+low*4))+parity*1024+low*2048+high*256,packed);
            }
    __syncthreads();
    read=(((((t<<9)&15360u)|(u<<5))^(t&92u))|((t&32u)<<3));
    uint4 vc[8];
#pragma unroll
    for(unsigned j=0;j<8;++j) {
        unsigned at=read^(j*4);
        unsigned x=shared_load4(bytes+at),y=shared_load4(bytes+at+128);
        unsigned z=shared_load4(bytes+(at^32u)+512),w=shared_load4(bytes+(at^32u)+640);
        vc[j]=make_uint4(x,y,z,w);
    }
    float sk[2][8];
#pragma unroll
    for(unsigned j=0;j<2;++j)
#pragma unroll
        for(unsigned group=0;group<8;++group)sk[j][group]=scale_half(word4(ks[j],group/2),group%2);
#pragma unroll
    for(unsigned j=0;j<2;++j)
#pragma unroll
        for(unsigned sector=0;sector<2;++sector)
#pragma unroll
            for(unsigned half=0;half<2;++half) {
                uint4 c=kc[j][sector*2+half];unsigned group=half*4+sector*2;
#pragma unroll
                for(unsigned part=0;part<2;++part)
#pragma unroll
                    for(unsigned odd=0;odd<2;++odd) {
                        unsigned x=word4(c,part*2),y=word4(c,part*2+1),byte=odd*2,step=(group+part)*2+odd;
                        float s=sk[j][group+part];
                        unsigned a0=dequant_pair<PACKED4>(code_byte(x,byte),code_byte(x,byte+1),s,s);
                        unsigned a1=dequant_pair<PACKED4>(code_byte(y,byte),code_byte(y,byte+1),s,s);
                        k[step][j]=make_uint2(a0,a1);
                    }
            }
#pragma unroll
    for(unsigned j=0;j<8;++j)
#pragma unroll
        for(unsigned step=0;step<4;++step) {
            unsigned pair_words[2];
#pragma unroll
            for(unsigned part=0;part<2;++part) {
                uint4 s=vs[(j/2)&1u][(step/2)*4+part*2+step%2];
                // Pair the codes with those same scale rows and P's K order:
                // 32*(step/2) + 4*u + 2*(step%2) + 16*part (+0,+1).
                // The raw transpose puts K bit1 in the word selector and
                // K bits4/5 in the byte selector, in that order.
                unsigned x=step%2?vc[j].y:vc[j].x,y=step%2?vc[j].w:vc[j].z,byte=part+(step/2)*2;
                pair_words[part]=dequant_pair<PACKED4>(code_byte(x,byte),code_byte(y,byte),
                    scale_half(j&4u?s.y:s.x,j&1u),scale_half(j&4u?s.w:s.z,j&1u));
            }
            v[step][j]=make_uint2(pair_words[0],pair_words[1]);
        }
    // Retire every raw shared reader before the caller reuses this arena.
    // Numeric faults were decided collectively at both scale admissions.
    __syncthreads();
    return false;
}
template<unsigned width> __device__ __forceinline__ void kv8_a_fragments(const bf16 *tile,uint4 (&out)[width/16]) {
    unsigned g=(threadIdx.x&31u)/4,u=threadIdx.x&3u;
#pragma unroll
    for(unsigned group=0;group<width/32;++group) {
        unsigned col=group*32+u*4;
        uint2 a=shared_load8(tile+kv8_index<width>(g,col)),b=shared_load8(tile+kv8_index<width>(g+8,col));
        uint2 c=shared_load8(tile+kv8_index<width>(g,col+16)),d=shared_load8(tile+kv8_index<width>(g+8,col+16));
        out[group*2]=make_uint4(a.x,b.x,c.x,d.x);out[group*2+1]=make_uint4(a.y,b.y,c.y,d.y);
    }
}
__device__ __forceinline__ void legacy_cache_tile(
        bf16 *tile,lie_cuda_span data,const int *ids,
        unsigned hk,unsigned base,unsigned n,bool sparse,bool &bad) {
    // Historical standalone BF16 staging; actual current BF16 and KV8
    // storage/multi producers are above.
    for (unsigned group=threadIdx.x;group<64*16;group+=128) {
        unsigned row=group/16,d=(group%16)*16,ki=base+row;
        unsigned values[8]={};
        if (ki<n) {
            unsigned token=sparse?ids[ki]:ki;
            size_t at=((size_t)token*2+hk)*256+d;
            uint4 lo=load16((const bf16*)data.data+at),hi=load16((const bf16*)data.data+at+8);
            values[0]=lo.x;values[1]=lo.y;values[2]=lo.z;values[3]=lo.w;
            values[4]=hi.x;values[5]=hi.y;values[6]=hi.z;values[7]=hi.w;
#pragma unroll
            for (unsigned j=0;j<8;++j) {
                bad|=!isfinite(__bfloat162float(__ushort_as_bfloat16((unsigned short)values[j]))) ||
                      !isfinite(__bfloat162float(__ushort_as_bfloat16((unsigned short)(values[j]>>16))));
            }
        }
#pragma unroll
        for (unsigned j=0;j<8;++j) *(unsigned *)(tile+tile_index<256>(row,d+j*2))=values[j];
    }
}
template<bool quantized,unsigned NCH,bool current_original=false,bool PACKED4=false> __device__ __forceinline__ void chunk_row(lie_cuda_attention_args a,unsigned n,bool sparse) {
    static_assert(!PACKED4 || quantized);
    constexpr bool plain=current_original && !quantized;
    unsigned r=blockIdx.x,hk=blockIdx.y,c=blockIdx.z,t=threadIdx.x,w=t/32,lane=t%32,g=lane/4,u=lane%4;
    unsigned start=c*512;if (start>=n) return;
    // KV8: raw codes/scales/P at byte0, persistent Q at byte16384. All raw
    // readers retire before P reuse. BF16 keeps separate KV/Q/P extents.
    __shared__ __align__(16) bf16 shared[quantized?12288:21504];
    bf16 *kv=shared,*q=shared+(quantized?8192:16384),*prob=quantized?shared:shared+20480;
    __shared__ float reduce[4*16],m[16],denom[16],alpha[16];
    bool bad=false;
    if constexpr(plain || quantized) {
        uint4 inputs[4];
#pragma unroll
        for(unsigned i=0;i<4;++i) {
            unsigned head=w+i*4;uint4 x=make_uint4(0,0,0,0);
            if(head<12)x=load16((const bf16*)a.q.data+((size_t)r*24+hk*12+head)*256+lane*8);
            bad|=!finite_words(x);
            inputs[i]=x;
        }
        if constexpr(quantized) {
#pragma unroll
            for(unsigned i=0;i<4;++i)shared_store16(q+kv8_index<256>(w+i*4,lane*8),inputs[i]);
        } else {
#pragma unroll
            for(unsigned sector=0;sector<2;++sector)
#pragma unroll
                for(unsigned row=0;row<2;++row) {
                    unsigned i=row*2+sector;
                    shared_store16(q+tile_index<256,true>(w+i*4,lane*8),inputs[i]);
                }
        }
    } else {
        for (unsigned i=t;i<16*256;i+=128) {
            bf16 b=i/256<12?((const bf16*)a.q.data)[((size_t)r*24+hk*12)*256+i]:__float2bfloat16_rn(0);
            q[tile_index<256>(i/256,i%256)]=b;bad|=!isfinite(__bfloat162float(b));
        }
    }
    if (t<16) { m[t]=-CUDART_INF_F;denom[t]=0; }
    // The first KV8 tile checks Q together with both scale planes before it
    // consumes Q. Keep the separate early Q gate for BF16/legacy storage.
    const bool query_bad=bad;
    if constexpr(!quantized)if (fault(a,bad)) return;
    float acc[8][4]={};
    unsigned tiles=(min(n-start,512u)+63)/64;
    for (unsigned tile=0;tile<tiles;++tile) {
        unsigned base=start+tile*64;bad=false;
        uint2 k_frag[16][2];
        uint2 v_packed[4][8];
        if constexpr(plain) {
            uint4 cache[16];const int *ids=(const int*)a.ids.data+(size_t)r*2052;
            bf16_cache_rows(cache,a.k,ids,hk,base,n,sparse,bad);
            if(fault(a,bad))return;
            bf16_k_fragments(kv,cache,k_frag);
            bad=false;
            bf16_cache_rows(cache,a.v,ids,hk,base,n,sparse,bad);
            if(fault(a,bad))return;
            bf16_cache_shared(kv,cache);
            __syncthreads();
        } else if constexpr(quantized) {
            if(quantized_operands<PACKED4>(a,kv,hk,base,n,sparse,tile==0 && query_bad,k_frag,v_packed))return;
        } else {
            legacy_cache_tile(kv,a.k,(const int*)a.ids.data+(size_t)r*2052,hk,base,n,sparse,bad);
            if (fault(a,bad)) return;
#pragma unroll
            for(unsigned step=0;step<256;step+=16) {
                unsigned k=(step/32)*32+(step%32)/8+u*4;
#pragma unroll
                for(unsigned j=0;j<2;++j) {
                    unsigned col=w*8+j*32+g;
                    k_frag[step/16][j]=make_uint2(tile_pair<256>(kv,col,k),tile_pair<256>(kv,col,k+16));
                }
            }
            // Legacy BF16 retains its preceding staging and kWidth4 mapping.
            __syncthreads();bad=false;
            legacy_cache_tile(kv,a.v,(const int*)a.ids.data+(size_t)r*2052,hk,base,n,sparse,bad);
            if(fault(a,bad))return;
#pragma unroll
            for(unsigned step=0;step<64;step+=16) {
                unsigned k=(step/32)*32+(step%32)/8+u*4;
#pragma unroll
                for(unsigned j=0;j<8;++j) {
                    unsigned col=w*8+j*32+g;
                    v_packed[step/16][j]=make_uint2(
                        pair(kv[tile_index<256>(k,col)],kv[tile_index<256>(k+1,col)]),
                        pair(kv[tile_index<256>(k+16,col)],kv[tile_index<256>(k+17,col)]));
                }
            }
        }
        float s[2][4]={};
        uint4 q_frag[16];
        if constexpr(quantized)kv8_a_fragments<256>(q,q_frag);
        else {
#pragma unroll
            for(unsigned step=0;step<256;step+=16)q_frag[step/16]=matrix_a<256,plain>(q,step);
        }
        // Four warps span N, as in the reference: columns w*8 and w*8+32.
#pragma unroll
        for (unsigned step=0;step<256;step+=16) {
            // Current original storage/multi share _chunk: BF16 kWidth2,
            // KV8 kWidth4. The legacy standalone entry keeps its old order.
            uint4 qa=q_frag[step/16];
#pragma unroll
            for (unsigned j=0;j<2;++j) {
                uint2 kb=k_frag[step/16][j];
                mma(s[j],qa.x,qa.y,qa.z,qa.w,kb.x,kb.y);
            }
        }
#pragma unroll
        for (unsigned j=0;j<2;++j) for (unsigned i=0;i<4;++i) {
            bool valid=base+w*8+j*32+u*2+i%2<n;s[j][i]=valid?__fmul_rn(s[j][i],0.0625f):-CUDART_INF_F;
            bad|=valid & !isfinite(s[j][i]);
        }
        if (fault(a,bad)) return;
#pragma unroll
        for (unsigned h=0;h<2;++h) {
            float mx=fmaxf(fmaxf(s[0][h*2],s[0][h*2+1]),fmaxf(s[1][h*2],s[1][h*2+1]));
            mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,2));mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,1));
            if (!u) reduce[w*16+g+h*8]=mx;
        }
        __syncthreads();
        if (t<16) {
            float next=fmaxf(m[t],fmaxf(fmaxf(reduce[t],reduce[t+32]),fmaxf(reduce[t+16],reduce[t+48])));
            alpha[t]=m[t]==-CUDART_INF_F?0:exponential(__fsub_rn(m[t],next));m[t]=next;
        }
        __syncthreads();
#pragma unroll
        for (unsigned j=0;j<2;++j) for (unsigned i=0;i<4;++i) {
            unsigned head=g+(i/2)*8,col=w*8+j*32+u*2+i%2;
            s[j][i]=base+col<n?exponential(__fsub_rn(s[j][i],m[head])):0;
        }
#pragma unroll
        for (unsigned j=0;j<8;++j) for (unsigned i=0;i<4;++i) acc[j][i]=__fmul_rn(acc[j][i],alpha[g+(i/2)*8]);
        if constexpr(plain)matrix_p(prob,s);
        else if constexpr(quantized) {
            unsigned address=(unsigned)__cvta_generic_to_shared(prob+kv8_index<64>(lane%16,w*8+(lane/16)*32));
            unsigned a0=probability_pair(s[0][0],s[0][1]);
            unsigned a1=probability_pair(s[0][2],s[0][3]);
            unsigned a2=probability_pair(s[1][0],s[1][1]);
            unsigned a3=probability_pair(s[1][2],s[1][3]);
            asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0],{%1,%2,%3,%4};"
                ::"r"(address),"r"(a0),"r"(a1),"r"(a2),"r"(a3):"memory");
        }
        else {
#pragma unroll
            for(unsigned j=0;j<2;++j)for(unsigned i=0;i<4;++i)
                prob[tile_index<64>(g+(i/2)*8,w*8+j*32+u*2+i%2)]=__float2bfloat16_rn(s[j][i]);
        }
        __syncthreads();
        // V was prepared before QK, as in the original input sequence.
        uint4 p_frag[4];
        if constexpr(quantized)kv8_a_fragments<64>(prob,p_frag);
        else {
#pragma unroll
            for(unsigned step=0;step<64;step+=16)p_frag[step/16]=matrix_a<64,plain>(prob,step);
        }
        if constexpr(plain) {
            uint4 v_frag[2][8];
#pragma unroll
            for(unsigned step=0;step<64;step+=32)
#pragma unroll
                for(unsigned j=0;j<8;++j)v_frag[step/32][j]=matrix_v(kv,step,w*8+j*32);
#pragma unroll
            for(unsigned step=0;step<64;step+=16) {
                uint4 pa=p_frag[step/16];
#pragma unroll
                for(unsigned j=0;j<8;++j) {
                    uint4 vb=v_frag[step/32][j];
                    mma(acc[j],pa.x,pa.y,pa.z,pa.w,step%32?vb.z:vb.x,step%32?vb.w:vb.y);
                }
            }
        } else {
#pragma unroll
            for(unsigned step=0;step<64;step+=16) {
                uint4 pa=p_frag[step/16];
#pragma unroll
                for(unsigned j=0;j<8;++j) {
                    uint2 vb=v_packed[step/16][j];
                    mma(acc[j],pa.x,pa.y,pa.z,pa.w,vb.x,vb.y);
                }
            }
        }
#pragma unroll
        for (unsigned h=0;h<2;++h) {
            float sum=__fadd_rn(__fadd_rn(__fadd_rn(s[0][2*h],s[0][2*h+1]),s[1][2*h]),s[1][2*h+1]);
            sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffffu,sum,2));sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffffu,sum,1));
            if (!u) reduce[w*16+g+h*8]=sum;
        }
        __syncthreads();
        if (t<16) denom[t]=__fmaf_rn(denom[t],alpha[t],__fadd_rn(__fadd_rn(reduce[t],reduce[t+32]),__fadd_rn(reduce[t+16],reduce[t+48])));
        // The following tile must not overwrite shared inputs before peers finish.
        __syncthreads();
    }
    bad=false;
#pragma unroll
    for (unsigned j=0;j<8;++j) for (unsigned i=0;i<4;++i) bad|=!isfinite(acc[j][i]);
    if (t<16) bad|=!isfinite(m[t]) | !isfinite(denom[t]) | (denom[t]<=0);
    if (fault(a,bad)) return;
    if constexpr(quantized || current_original) {
        // Reproduce the retained original _chunks/_chunks_multi PTX's final
        // MMA-to-blocked shared exchange. The retired lower 16 KiB KV arena
        // holds every padded head for both quantized and BF16 storage paths;
        // each lane stores eight complete four-FP32 accumulator words.
        unsigned char *arena=(unsigned char*)kv;
        unsigned write=((((t<<4)&384u)|(t&96u))^
            ((t&1u?8256u:0u)|(t&4u?4128u:0u)))+((t<<3)&16u);
#pragma unroll
        for(unsigned j=0;j<8;++j) {
            shared_store16((bf16*)(arena+write+j*512),
                make_uint4(__float_as_uint(acc[j][0]),__float_as_uint(acc[j][1]),
                           __float_as_uint(acc[j][2]),__float_as_uint(acc[j][3])));
        }
        __syncthreads();
        unsigned read=((((t<<6)&3584u)|((t<<4)&112u))^
            (t&64u?4128u:0u));
        const bool aligned=!((uintptr_t)a.partial_o.data&15u);
#pragma unroll
        for(unsigned j=0;j<4;++j) {
            uint4 low=shared_load16(arena+read+j*128);
            uint4 high=shared_load16(arena+(read^64u)+8192u+j*128);
            uint4 first=make_uint4(low.x,low.y,high.x,high.y);
            unsigned head=(t>>6)+j*2,d=(t&63u)*4;
            float *out=(float*)a.partial_o.data+(((size_t)r*NCH+c)*24+hk*12+head)*256+d;
            if(aligned)*(uint4*)out=first;
            else {
                out[0]=__uint_as_float(first.x);out[1]=__uint_as_float(first.y);
                out[2]=__uint_as_float(first.z);out[3]=__uint_as_float(first.w);
            }
            if(j<2) {
                uint4 second=make_uint4(low.z,low.w,high.z,high.w);
                float *other=out+8*256;
                if(aligned)*(uint4*)other=second;
                else {
                    other[0]=__uint_as_float(second.x);other[1]=__uint_as_float(second.y);
                    other[2]=__uint_as_float(second.z);other[3]=__uint_as_float(second.w);
                }
            }
        }
    } else {
#pragma unroll
        for (unsigned j=0;j<8;++j) for (unsigned i=0;i<4;++i) {
            unsigned h=g+(i/2)*8,d=w*8+j*32+u*2+i%2;
            if (h<12) ((float*)a.partial_o.data)[(((size_t)r*NCH+c)*24+hk*12+h)*256+d]=acc[j][i];
        }
    }
    if (t<12) { size_t at=((size_t)r*NCH+c)*24+hk*12+t;((float*)a.partial_m.data)[at]=m[t];((float*)a.partial_l.data)[at]=denom[t]; }
}
template<bool quantized,bool PACKED4=false> __global__ __launch_bounds__(128) void chunks(lie_cuda_attention_args a) {
    unsigned r=blockIdx.x;if(((const unsigned*)a.plan_status.data)[r])return;
    chunk_row<quantized,5,false,PACKED4>(a,((const int*)a.counts.data)[r],((const int*)a.sparse.data)[r]!=0);
}
template<bool quantized> __global__ void merge(lie_cuda_attention_args a) {
    unsigned r=blockIdx.x,h=blockIdx.y,t=threadIdx.x;
    if (((const unsigned*)a.plan_status.data)[r] || ((const unsigned*)a.chunk_status.data)[r]) return;
    unsigned n=((const int*)a.counts.data)[r];float m=-CUDART_INF_F,l=0,o[4]={};bool bad=false;
    for (unsigned c=0;c<(n+511)/512;++c) {
        size_t at=((size_t)r*5+c)*24+h;float cm=((const float*)a.partial_m.data)[at],cl=((const float*)a.partial_l.data)[at];
        bad|=!isfinite(cm) || !isfinite(cl) || cl<=0;float next=fmaxf(m,cm),x=m==-CUDART_INF_F?0:exponential(__fsub_rn(m,next)),y=exponential(__fsub_rn(cm,next));
#pragma unroll
        for (unsigned i=0;i<4;++i) { float co=((const float*)a.partial_o.data)[at*256+t*4+i];bad|=!isfinite(co);o[i]=__fmaf_rn(o[i],x,__fmul_rn(co,y)); }
        l=__fmaf_rn(l,x,__fmul_rn(cl,y));m=next;
    }
    bad|=!isfinite(l) || l<=0;
    if constexpr (quantized) normalize_h32(o,l);
    else {
#pragma unroll
        for (unsigned i=0;i<4;++i) o[i]=divide(o[i],l);
    }
    bf16 out[4];
#pragma unroll
    for (unsigned i=0;i<4;++i) { out[i]=__float2bfloat16_rn(o[i]);bad|=!isfinite(__bfloat162float(out[i])); }
    if (__syncthreads_or(bad)) { if (!t) atomicOr((unsigned*)a.status.data,(unsigned)LIE_ATTENTION_NUMERIC);return; }
#pragma unroll
    for (unsigned i=0;i<4;++i) ((bf16*)a.out.data)[((size_t)r*24+h)*256+t*4+i]=out[i];
}
// Table dispatch follows unchanged attn_multi, with explicit LIE fault work.
__global__ void plan_multi(lie_cuda_attention_args a,lie_attn_multi_device m) {
    unsigned r=blockIdx.x,t=threadIdx.x,flag=0;int pos=m.posr[r],s=m.sid[r];
    if(pos<0 || (unsigned)pos>=a.capacity || s<0 || (unsigned)s>=m.streams)flag|=LIE_ATTENTION_POSITION;
    if(*(const unsigned*)a.prep_status.data)flag|=LIE_ATTENTION_UPSTREAM;
    if(!flag && m.pool_status[s])flag|=LIE_ATTENTION_UPSTREAM;
    if(!flag) {
        unsigned end=(unsigned)pos+1;bool sparse=end/4>512;
        if(sparse) {
            if(((const unsigned*)a.selection_status.data)[r])flag|=LIE_ATTENTION_UPSTREAM;
            unsigned n=2048+end%4;
            if(((const int*)a.counts.data)[r]!=(int)n || ((const int*)a.sparse.data)[r]!=1)flag|=LIE_ATTENTION_SELECTION;
            if(!flag) {
                const int *ids=(const int*)a.ids.data+(size_t)r*2052;
                for(unsigned i=t;i<n;i+=blockDim.x) {
                    int v=ids[i];bool invalid=v<0 || (unsigned)v>=end;
                    if(i<2048)invalid|=v%4!=(int)(i%4) || (unsigned)v>=end-end%4;
                    else invalid|=(unsigned)v!=end-end%4+i-2048;
                    if(i)invalid|=v<=ids[i-1] || (i%4 && (int64_t)v!=(int64_t)ids[i-1]+1);
                    if(invalid)flag|=LIE_ATTENTION_SELECTION;
                }
            }
        }
        // Wholly dense streams never select: their counts/IDs may be untouched.
    }
    if(__syncthreads_or((flag&LIE_ATTENTION_SELECTION)!=0))flag|=LIE_ATTENTION_SELECTION;
    if(!t) {
        ((unsigned*)a.plan_status.data)[r]=flag;((unsigned*)a.chunk_status.data)[r]=0;
        if(flag)atomicOr((unsigned*)a.status.data,flag);
    }
}
__global__ void plan_multi_storage(lie_cuda_attention_args a,lie_attn_multi_device m,const unsigned *capacities) {
    unsigned r=blockIdx.x,t=threadIdx.x,flag=0;int pos=m.posr[r],s=m.sid[r];
    if(s<0 || (unsigned)s>=m.streams || pos<0 || (unsigned)pos>=capacities[s])flag|=LIE_ATTENTION_POSITION;
    if(*(const unsigned*)a.prep_status.data)flag|=LIE_ATTENTION_UPSTREAM;
    if(!flag && m.pool_status[s])flag|=LIE_ATTENTION_UPSTREAM;
    if(!flag) {
        unsigned end=(unsigned)pos+1;bool sparse=end/4>512;
        if(sparse) {
            if(((const unsigned*)a.selection_status.data)[r])flag|=LIE_ATTENTION_UPSTREAM;
            unsigned n=2048+end%4;
            if(((const int*)a.counts.data)[r]!=(int)n || ((const int*)a.sparse.data)[r]!=1)flag|=LIE_ATTENTION_SELECTION;
            if(!flag) {
                const int *ids=(const int*)a.ids.data+(size_t)r*2052;
                for(unsigned i=t;i<n;i+=blockDim.x) {
                    int v=ids[i];bool invalid=v<0 || (unsigned)v>=end;
                    if(i<2048)invalid|=v%4!=(int)(i%4) || (unsigned)v>=end-end%4;
                    else invalid|=(unsigned)v!=end-end%4+i-2048;
                    if(i)invalid|=v<=ids[i-1] || (i%4 && (int64_t)v!=(int64_t)ids[i-1]+1);
                    if(invalid)flag|=LIE_ATTENTION_SELECTION;
                }
            }
        }
    }
    if(__syncthreads_or((flag&LIE_ATTENTION_SELECTION)!=0))flag|=LIE_ATTENTION_SELECTION;
    if(!t) {
        ((unsigned*)a.plan_status.data)[r]=flag;((unsigned*)a.chunk_status.data)[r]=0;
        if(flag)atomicOr((unsigned*)a.status.data,flag);
    }
}
template<bool quantized,unsigned NCH,bool PACKED4=false> __global__ __launch_bounds__(128) void chunks_multi(lie_cuda_attention_args a,lie_attn_multi_device m) {
    unsigned r=blockIdx.x;if(((const unsigned*)a.plan_status.data)[r])return;
    unsigned s=(unsigned)m.sid[r],n=(unsigned)m.posr[r]+1;bool sparse=n/4>512;
    if(sparse)n=((const int*)a.counts.data)[r];
    a.k.data=lie_attn_cache(m,s,0);a.v.data=lie_attn_cache(m,s,1);
    a.k_scales.data=lie_attn_cache(m,s,2);a.v_scales.data=lie_attn_cache(m,s,3);
    chunk_row<quantized,NCH,true,PACKED4>(a,n,sparse);
}
// Current original merge: warp+4*j heads, eight contiguous channels per
// lane; metadata keeps its independent lane%16 layout. KV8 H32 uses the
// complete retained original shared/matrix conversion, not a lane remapping
// of the preceding four-channel normalization helper. Serial/storage and
// multi share this body as the original shares _merge_row.
__device__ __forceinline__ float2 subtract_pair(float a0,float a1,float b0,float b1) {
    float2 v;
    asm("{.reg .b64 a,b,c; mov.b64 a,{%2,%3}; mov.b64 b,{%4,%5};\n"
        "sub.f32x2 c,a,b; mov.b64 {%0,%1},c;}"
        :"=f"(v.x),"=f"(v.y):"f"(a0),"f"(a1),"f"(b0),"f"(b1));return v;
}
__device__ __forceinline__ float2 merge_pair(float o0,float o1,float c0,float c1,float a,float b) {
    float2 v;
    asm("{.reg .b64 o,c,x,y,z; mov.b64 o,{%2,%3}; mov.b64 c,{%4,%5};\n"
        "mov.b64 x,{%6,%6}; mov.b64 y,{%7,%7}; mul.f32x2 z,c,y;\n"
        "fma.rn.f32x2 o,o,x,z; mov.b64 {%0,%1},o;}"
        :"=f"(v.x),"=f"(v.y):"f"(o0),"f"(o1),"f"(c0),"f"(c1),"f"(a),"f"(b));return v;
}
__device__ __forceinline__ void matrix_store_words(void *p,uint4 v) {
    unsigned address=(unsigned)__cvta_generic_to_shared(p);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0],{%1,%2,%3,%4};"
        ::"r"(address),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory");
}
__device__ __forceinline__ float4 shared_float4(const void *p) {
    unsigned address=(unsigned)__cvta_generic_to_shared(p);float4 v;
    asm volatile("{.reg .b64 a,b; ld.shared.v2.b64 {a,b},[%4];\n"
        "mov.b64 {%0,%1},a; mov.b64 {%2,%3},b;}"
        :"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(address):"memory");return v;
}
__device__ __forceinline__ unsigned h32_output_pair(float a,float b) {
    unsigned v;
    asm("{.reg .b64 x,s; .reg .b32 lo,hi; mov.b64 x,{%1,%2};\n"
        "mov.b64 s,{0f3E3504F3,0f3E3504F3}; mul.f32x2 x,x,s;\n"
        "mov.b64 {lo,hi},x; cvt.rn.bf16x2.f32 %0,hi,lo;}"
        :"=r"(v):"f"(a),"f"(b));return v;
}
__device__ __forceinline__ void output_words(bf16 *p,uint4 v) {
    if(!((uintptr_t)p&15u))*(uint4*)p=v;
    else {unsigned *words=(unsigned*)p;words[0]=v.x;words[1]=v.y;words[2]=v.z;words[3]=v.w;}
}
__device__ __forceinline__ void merge_h32(float (&o)[4][8],unsigned char *arena,uint4 (&out)[4]) {
    // The first H2 stage already consumed normalization in merge_row, with
    // the original reciprocal multiply/FMA rounding. Complete local H8 here.
#pragma unroll
    for(unsigned j=0;j<4;++j)
#pragma unroll
        for(unsigned bit=2;bit<=4;bit*=2)
#pragma unroll
            for(unsigned base=0;base<8;base+=bit*2)
#pragma unroll
                for(unsigned i=0;i<bit;++i) {
                    float a=o[j][base+i],b=o[j][base+i+bit];
                    o[j][base+i]=__fadd_rn(a,b);o[j][base+i+bit]=__fsub_rn(a,b);
                }
    unsigned t=threadIdx.x;
    unsigned write=((t<<4)&1952u)|((t&1u)<<6)|((t<<2)&16u);
    unsigned read=((t<<4)&32u)+((t<<5)&512u)+
        ((((t<<2)&400u)|((0u-(t&1u))&2112u))^((t<<3)&64u));
    uint4 tile[4][2];
#pragma unroll
    for(unsigned j=0;j<4;++j) {
        // Retire the denominator reads and then each preceding matrix pass.
        __syncthreads();
        shared_store16((bf16*)(arena+write),make_uint4(__float_as_uint(o[j][0]),__float_as_uint(o[j][1]),__float_as_uint(o[j][2]),__float_as_uint(o[j][3])));
        shared_store16((bf16*)(arena+(write^64u)+2048),make_uint4(__float_as_uint(o[j][4]),__float_as_uint(o[j][5]),__float_as_uint(o[j][6]),__float_as_uint(o[j][7])));
        __syncthreads();
        tile[j][0]=matrix_load((const bf16*)(arena+read));
        tile[j][1]=matrix_load((const bf16*)(arena+read+1024));
    }
    uint4 transformed[4][2];
#pragma unroll
    for(unsigned j=0;j<4;++j) {
        float sum[4],diff[4];
#pragma unroll
        for(unsigned i=0;i<4;++i) {
            uint4 v=tile[j][i/2];
            float a=__uint_as_float(i%2?v.z:v.x),b=__uint_as_float(i%2?v.w:v.y);
            float s=__fadd_rn(a,b),d=__fsub_rn(a,b);
            float peer=__shfl_xor_sync(0xffffffffu,t&8u?s:d,8);
            float low=t&8u?peer:s,high=t&8u?d:peer;
            sum[i]=__fadd_rn(low,high);diff[i]=__fsub_rn(low,high);
        }
        transformed[j][0]=make_uint4(__float_as_uint(sum[0]),__float_as_uint(diff[0]),__float_as_uint(sum[1]),__float_as_uint(diff[1]));
        transformed[j][1]=make_uint4(__float_as_uint(sum[2]),__float_as_uint(diff[2]),__float_as_uint(sum[3]),__float_as_uint(diff[3]));
    }
    unsigned back=((t<<4)&1920u)|((t&3u)<<5)|((t<<2)&16u);
#pragma unroll
    for(unsigned j=0;j<4;++j) {
        // Final initial-stage reads retire here; subsequent output reads must
        // retire before the next matrix-store pass overwrites the same arena.
        __syncthreads();
        matrix_store_words(arena+read,transformed[j][0]);
        matrix_store_words(arena+read+1024,transformed[j][1]);
        __syncthreads();
        float4 a=shared_float4(arena+back),b=shared_float4(arena+(back^64u)+2048);
        unsigned p0=h32_output_pair(a.x,a.y),p1=h32_output_pair(a.z,a.w);
        unsigned p2=h32_output_pair(b.x,b.y),p3=h32_output_pair(b.z,b.w);
        out[j]=make_uint4(p0,p1,p2,p3);
    }
}
template<bool quantized,unsigned NCH> __device__ __forceinline__ void merge_row(lie_cuda_attention_args a,unsigned n) {
    unsigned r=blockIdx.x,t=threadIdx.x,warp=t/32,lane=t&31u,hk=blockIdx.y;
    float maximum[4]={-CUDART_INF_F,-CUDART_INF_F,-CUDART_INF_F,-CUDART_INF_F};
    float o[4][8]={},meta_max=-CUDART_INF_F,denom=0;bool bad=false;
    unsigned meta=t&15u;
    for(unsigned c=0;c<(n+511)/512;++c) {
        float cm[4],cl[4];uint4 inputs[4][2];
#pragma unroll
        for(unsigned j=0;j<4;++j) {
            unsigned head=hk*12+warp+j*4;size_t at=((size_t)r*NCH+c)*24+head;
            cm[j]=-CUDART_INF_F;cl[j]=0;inputs[j][0]=inputs[j][1]=make_uint4(0,0,0,0);
            if(j<3) {
                cm[j]=((const float*)a.partial_m.data)[at];cl[j]=((const float*)a.partial_l.data)[at];
                bad|=!isfinite(cm[j]) || !isfinite(cl[j]) || cl[j]<=0;
                const float *co=(const float*)a.partial_o.data+at*256+lane*8;
                inputs[j][0]=load16(co);inputs[j][1]=load16(co+4);
            }
        }
        float next[4],alpha[4],beta[4];
#pragma unroll
        for(unsigned j=0;j<4;++j)next[j]=cl[j]>0?fmaxf(maximum[j],cm[j]):maximum[j];
#pragma unroll
        for(unsigned j=0;j<4;j+=2) {
            float2 da=subtract_pair(maximum[j],maximum[j+1],next[j],next[j+1]);
            float2 db=subtract_pair(cm[j],cm[j+1],next[j],next[j+1]);
            alpha[j]=cl[j]>0?(maximum[j]==-CUDART_INF_F?0:exponential(da.x)):1;
            alpha[j+1]=cl[j+1]>0?(maximum[j+1]==-CUDART_INF_F?0:exponential(da.y)):1;
            beta[j]=cl[j]>0?exponential(db.x):0;beta[j+1]=cl[j+1]>0?exponential(db.y):0;
        }
#pragma unroll
        for(unsigned j=0;j<4;++j) {
#pragma unroll
            for(unsigned i=0;i<8;i+=2) {
                uint4 v=inputs[j][i/4];
                float a0=__uint_as_float(i%4?v.z:v.x),a1=__uint_as_float(i%4?v.w:v.y);
                bad|=j<3 && (!isfinite(a0) || !isfinite(a1));
                float2 vout=merge_pair(o[j][i],o[j][i+1],a0,a1,alpha[j],beta[j]);
                o[j][i]=vout.x;o[j][i+1]=vout.y;
            }
            maximum[j]=next[j];
        }
        size_t at=((size_t)r*NCH+c)*24+hk*12+meta;
        float m=meta<12?((const float*)a.partial_m.data)[at]:-CUDART_INF_F;
        float l=meta<12?((const float*)a.partial_l.data)[at]:0;
        bad|=meta<12 && (!isfinite(m) || !isfinite(l) || l<=0);
        bool valid=l>0;float next_meta=valid?fmaxf(meta_max,m):meta_max;
        float alpha_meta=valid?(meta_max==-CUDART_INF_F?0:exponential(__fsub_rn(meta_max,next_meta))):1;
        float beta_meta=valid?exponential(__fsub_rn(m,next_meta)):0;
        denom=__fmaf_rn(denom,alpha_meta,__fmul_rn(l,beta_meta));meta_max=next_meta;
    }
    bad|=meta<12 && (!isfinite(denom) || denom<=0);
    __shared__ __align__(16) unsigned char arena[quantized?4096:64];
    // The reference has replicated metadata stores. Native admits one writer
    // per head; the numerical value/layout stays and write races are avoided.
    if(t<16) {
        unsigned address=(unsigned)__cvta_generic_to_shared(arena+((t&3u)<<4)+(t&12u));
        asm volatile("st.shared.b32 [%0],%1;"::"r"(address),"f"(denom):"memory");
    }
    __syncthreads();
    uint4 denominators=shared_load16(arena+warp*16);
#pragma unroll
    for(unsigned j=0;j<4;++j) {
        float divisor=j<3?__uint_as_float(word4(denominators,j)):1;
        if constexpr(quantized) {
            // The original compiled div.full/H32 combines the even element's
            // reciprocal multiply with the first butterfly, after rounding
            // the odd product. Separate RN divides/adds lose that boundary.
            // A valid softmax denominator is normal and lies in [1,2051].
            float inv;asm("rcp.approx.f32 %0,%1;":"=f"(inv):"f"(divisor));
#pragma unroll
            for(unsigned i=0;i<8;i+=2) {
                float even=o[j][i],odd=__fmul_rn(o[j][i+1],inv);
                o[j][i]=__fmaf_rn(even,inv,odd);o[j][i+1]=__fmaf_rn(even,inv,-odd);
            }
        } else {
#pragma unroll
            for(unsigned i=0;i<8;++i)o[j][i]=divide(o[j][i],divisor);
        }
    }
    uint4 out[4];
    if constexpr(quantized)merge_h32(o,arena,out);
    else {
#pragma unroll
        for(unsigned j=0;j<4;++j) {
            unsigned p0=probability_pair(o[j][0],o[j][1]),p1=probability_pair(o[j][2],o[j][3]);
            unsigned p2=probability_pair(o[j][4],o[j][5]),p3=probability_pair(o[j][6],o[j][7]);
            out[j]=make_uint4(p0,p1,p2,p3);
        }
    }
#pragma unroll
    for(unsigned j=0;j<3;++j)bad|=!finite_words(out[j]);
    if(__syncthreads_or(bad)) {if(!t)atomicOr((unsigned*)a.status.data,(unsigned)LIE_ATTENTION_NUMERIC);return;}
#pragma unroll
    for(unsigned j=0;j<3;++j)
        output_words((bf16*)a.out.data+((size_t)r*24+hk*12+warp+j*4)*256+lane*8,out[j]);
}
template<bool quantized,unsigned NCH> __global__ __launch_bounds__(128) void merge_multi(lie_cuda_attention_args a,lie_attn_multi_device mtab) {
    unsigned r=blockIdx.x;
    if(((const unsigned*)a.plan_status.data)[r] || ((const unsigned*)a.chunk_status.data)[r])return;
    unsigned n=(unsigned)mtab.posr[r]+1;
    if(n/4>512)n=((const int*)a.counts.data)[r];
    merge_row<quantized,NCH>(a,n);
}
template<bool quantized,unsigned NCH,bool PACKED4=false> cudaError_t multi_kernels(const lie_cuda_attn_multi_args *a,lie_attn_multi_device m,unsigned chunks,cudaStream_t stream) {
    chunks_multi<quantized,NCH,PACKED4><<<dim3(a->prep.rows,2,chunks),128,0,stream>>>(a->attention,m);
    cudaError_t r=cudaGetLastError();if(r!=cudaSuccess)return r;
    merge_multi<quantized,NCH><<<dim3(a->prep.rows,2),128,0,stream>>>(a->attention,m);
    return cudaGetLastError();
}
template<bool quantized,bool PACKED4=false> cudaError_t multi_dispatch(const lie_cuda_attn_multi_args *a,lie_attn_multi_device m,unsigned nch,unsigned chunks,cudaStream_t stream) {
    switch(nch) {
        case 1:return multi_kernels<quantized,1,PACKED4>(a,m,chunks,stream);
        case 2:return multi_kernels<quantized,2,PACKED4>(a,m,chunks,stream);
        case 3:return multi_kernels<quantized,3,PACKED4>(a,m,chunks,stream);
        case 4:return multi_kernels<quantized,4,PACKED4>(a,m,chunks,stream);
        default:return multi_kernels<quantized,5,PACKED4>(a,m,chunks,stream);
    }
}
// Original scalar-window geometry with compact NCH and grouped HK merge.
__global__ void plan_storage(lie_cuda_attention_args a) {
    unsigned r=blockIdx.x,t=threadIdx.x,flag=0;int p=*(const int*)a.position.data;
    if (p<0 || (uint64_t)(unsigned)p+a.rows>a.context) flag|=LIE_ATTENTION_POSITION;
    if (*(const unsigned*)a.prep_status.data || ((const unsigned*)a.selection_status.data)[r]) flag|=LIE_ATTENTION_UPSTREAM;
    if (!flag && a.capacity>2048) {
        unsigned end=(unsigned)p+r+1,sp=end/4>512,n=sp?2048+end%4:end;
        if (((const int*)a.counts.data)[r]!=(int)n || ((const int*)a.sparse.data)[r]!=(int)sp) flag|=LIE_ATTENTION_SELECTION;
        if (sp && !flag) {
            const int *id=(const int*)a.ids.data+(size_t)r*2052;
            for (unsigned i=t;i<n;i+=blockDim.x) {
                int v=id[i];bool invalid=v<0 || (unsigned)v>=end;
                if (i<2048) invalid|=v%4!=(int)(i%4) || (unsigned)v>=end-end%4;
                else invalid|=(unsigned)v!=end-end%4+i-2048;
                if (i) invalid|=v<=id[i-1] || (i%4 && (int64_t)v!=(int64_t)id[i-1]+1);
                if (invalid) flag|=LIE_ATTENTION_SELECTION;
            }
        }
    }
    // Non-selection errors are uniform. The only distributed flag is selection.
    if (__syncthreads_or((flag&LIE_ATTENTION_SELECTION)!=0)) flag|=LIE_ATTENTION_SELECTION;
    if (!t) {
        ((unsigned*)a.plan_status.data)[r]=flag;((unsigned*)a.chunk_status.data)[r]=0;
        // A single row has one producer CTA and can replace the prior status.
        // Chunks/merge consume it only after this kernel on the same stream.
        if (a.rows==1) *(unsigned*)a.status.data=flag;
        else if (flag) atomicOr((unsigned*)a.status.data,flag);
    }
}
template<bool quantized,unsigned NCH,bool QSA,bool PACKED4=false> __global__ __launch_bounds__(128) void chunks_storage(lie_cuda_attention_args a) {
    unsigned r=blockIdx.x;if(((const unsigned*)a.plan_status.data)[r])return;
    unsigned n=(unsigned)*(const int*)a.position.data+r+1;bool sparse=false;
    if constexpr(QSA) { sparse=n/4>512;if(sparse)n=((const int*)a.counts.data)[r]; }
    chunk_row<quantized,NCH,true,PACKED4>(a,n,sparse);
}
template<bool quantized,unsigned NCH,bool QSA> __global__ __launch_bounds__(128) void merge_storage(lie_cuda_attention_args a) {
    unsigned r=blockIdx.x;
    if(((const unsigned*)a.plan_status.data)[r] || ((const unsigned*)a.chunk_status.data)[r])return;
    unsigned n=(unsigned)*(const int*)a.position.data+r+1;
    if constexpr(QSA) { if(n/4>512)n=((const int*)a.counts.data)[r]; }
    merge_row<quantized,NCH>(a,n);
}
template<bool quantized,unsigned NCH,bool PACKED4=false> cudaError_t storage_kernels(const lie_cuda_attention_args *a,unsigned chunks,cudaStream_t stream) {
    constexpr bool QSA=NCH==5;
    chunks_storage<quantized,NCH,QSA,PACKED4><<<dim3(a->rows,2,chunks),128,0,stream>>>(*a);
    cudaError_t r=cudaGetLastError();if(r!=cudaSuccess)return r;
    merge_storage<quantized,NCH,QSA><<<dim3(a->rows,2),128,0,stream>>>(*a);
    return cudaGetLastError();
}
template<bool quantized,bool PACKED4=false> cudaError_t storage_dispatch(const lie_cuda_attention_args *a,unsigned nch,unsigned chunks,cudaStream_t stream) {
    switch(nch) {
        case 1:return storage_kernels<quantized,1,PACKED4>(a,chunks,stream);
        case 2:return storage_kernels<quantized,2,PACKED4>(a,chunks,stream);
        case 3:return storage_kernels<quantized,3,PACKED4>(a,chunks,stream);
        case 4:return storage_kernels<quantized,4,PACKED4>(a,chunks,stream);
        default:return storage_kernels<quantized,5,PACKED4>(a,chunks,stream);
    }
}
template<bool SERIAL_ATTENTION> __global__ void gate(lie_cuda_attn_gate_args a,const unsigned *attention_status) {
    unsigned r=blockIdx.x,h=blockIdx.y,t=threadIdx.x;
    unsigned attention_fault=0;
    if constexpr(SERIAL_ATTENTION) attention_fault=*attention_status;
    if (*(const unsigned*)a.upstream_status.data || attention_fault) {
        if (!t) atomicOr((unsigned*)a.status.data,attention_fault|(unsigned)LIE_ATTN_GATE_UPSTREAM);
        return;
    }
    bf16 out[4];float sum=0;bool bad=false;
#pragma unroll
    for (unsigned i=0;i<4;++i) {
        float x=__bfloat162float(((const bf16*)a.input.data)[((size_t)r*24+h)*256+t*4+i]);
        float g=__bfloat162float(((const bf16*)a.projected.data)[(size_t)r*13952+h*512+256+t*4+i]);bad|=!isfinite(x) || !isfinite(g);
        out[i]=__float2bfloat16_rn(divide(x,__fadd_rn(1.0f,exponential(-g))));float f=__bfloat162float(out[i]);bad|=!isfinite(f);sum=__fadd_rn(sum,f);
    }
    for (unsigned bit=4;bit;bit/=2) sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffffu,sum,bit,8));
    bad|=!isfinite(sum);
    if (__syncthreads_or(bad)) { if (!t) atomicOr((unsigned*)a.status.data,(unsigned)LIE_ATTN_GATE_NUMERIC);return; }
#pragma unroll
    for (unsigned i=0;i<4;++i) ((bf16*)a.out.data)[((size_t)r*24+h)*256+t*4+i]=out[i];
    if (!(t%8)) ((float*)a.sums.data)[(size_t)r*192+h*8+t/8]=sum;
}
lie_status result(cudaError_t c,lie_error *e) { if (c==cudaSuccess) return LIE_OK;if (e) std::snprintf(e->message,sizeof(e->message),"CUDA attention: %s; drain stream",cudaGetErrorString(c));return LIE_BACKEND_FAILED; }
}
extern "C" lie_status lie_cuda_attention_enqueue(const lie_cuda_attention_args *a,lie_error *e) {
    lie_cuda_attention_sizes s;lie_status st=lie_cuda_attention_validate(a,&s,e);if (st!=LIE_OK) return st;cudaStream_t stream=(cudaStream_t)a->stream;
    cudaError_t c=cudaMemsetAsync(a->status.data,0,4,stream);if (c!=cudaSuccess) return result(c,e);
    plan<<<a->rows,128,0,stream>>>(*a);if ((c=cudaGetLastError())!=cudaSuccess) return result(c,e);
    unsigned count=((a->context<2051?a->context:2051)+511)/512;dim3 grid(a->rows,2,count);
    if (a->bits==4) chunks<true,true><<<grid,128,0,stream>>>(*a);
    else if (a->bits) chunks<true><<<grid,128,0,stream>>>(*a);else chunks<false><<<grid,128,0,stream>>>(*a);
    if ((c=cudaGetLastError())!=cudaSuccess) return result(c,e);
    if (a->bits) merge<true><<<dim3(a->rows,24),64,0,stream>>>(*a);else merge<false><<<dim3(a->rows,24),64,0,stream>>>(*a);
    return result(cudaGetLastError(),e);
}
extern "C" lie_status lie_cuda_attention_storage_enqueue(const lie_cuda_attention_args *a,uint32_t capacity,lie_error *e) {
    lie_cuda_attention_sizes sizes;lie_status st=lie_cuda_attention_storage_validate(a,capacity,&sizes,e);if(st!=LIE_OK)return st;
    cudaStream_t stream=(cudaStream_t)a->stream;
    cudaError_t r=a->rows==1?cudaSuccess:cudaMemsetAsync(a->status.data,0,4,stream);
    if(r==cudaSuccess) { plan_storage<<<a->rows,128,0,stream>>>(*a);r=cudaGetLastError(); }
    unsigned nch=((a->capacity<2051?a->capacity:2051)+511)/512;
    unsigned keys=a->context;if(a->capacity>2048 && keys>2051)keys=2051;
    unsigned chunks=(keys+511)/512;if(chunks>nch)chunks=nch;
    if(r==cudaSuccess) {
        if(a->bits==4)r=storage_dispatch<true,true>(a,nch,chunks,stream);
        else r=a->bits?storage_dispatch<true>(a,nch,chunks,stream):storage_dispatch<false>(a,nch,chunks,stream);
    }
    return result(r,e);
}
// Private composition entry, after whole-cohort metadata validation.
extern "C" lie_status lie_cuda_attention_multi_enqueue(const lie_cuda_attn_multi_args *a,lie_error *e) {
    cudaStream_t stream=(cudaStream_t)a->prep.stream;cudaError_t r=cudaMemsetAsync(a->attention.status.data,0,4,stream);
    lie_attn_multi_device m=lie_attn_multi_device_view(a);
    if(r==cudaSuccess) { plan_multi<<<a->prep.rows,128,0,stream>>>(a->attention,m);r=cudaGetLastError(); }
    unsigned capacity=a->prep.capacity,keys=0,nch=((capacity<2051?capacity:2051)+511)/512;
    const lie_row_tables_segment *v=(const lie_row_tables_segment*)a->tables.segments.data;
    for(unsigned s=0;s<a->tables.streams;++s) { unsigned end=v[s].first+v[s].rows;if(end>keys)keys=end; }
    if(capacity>2048 && keys>2051)keys=2051;
    unsigned chunks=(keys+511)/512;if(chunks>nch)chunks=nch;
    if(r==cudaSuccess) {
        if(a->prep.bits==4)r=multi_dispatch<true,true>(a,m,nch,chunks,stream);
        else r=a->prep.bits?multi_dispatch<true>(a,m,nch,chunks,stream):multi_dispatch<false>(a,m,nch,chunks,stream);
    }
    return result(r,e);
}
extern "C" lie_status lie_cuda_attention_multi_storage_enqueue(const lie_cuda_attn_multi_storage *s,lie_error *e) {
    const lie_cuda_attn_multi_args *a=s->args;
    cudaStream_t stream=(cudaStream_t)a->prep.stream;cudaError_t r=cudaMemsetAsync(a->attention.status.data,0,4,stream);
    lie_attn_multi_device m=lie_attn_multi_device_view(a);
    if(r==cudaSuccess) { plan_multi_storage<<<a->prep.rows,128,0,stream>>>(a->attention,m,(const unsigned*)s->device_capacities.data);r=cudaGetLastError(); }
    unsigned capacity=a->prep.capacity,keys=0,nch=((capacity<2051?capacity:2051)+511)/512;
    const lie_row_tables_segment *v=(const lie_row_tables_segment*)a->tables.segments.data;
    for(unsigned i=0;i<a->tables.streams;++i) { unsigned end=v[i].first+v[i].rows;if(end>keys)keys=end; }
    if(capacity>2048 && keys>2051)keys=2051;
    unsigned chunks=(keys+511)/512;if(chunks>nch)chunks=nch;
    if(r==cudaSuccess) {
        if(a->prep.bits==4)r=multi_dispatch<true,true>(a,m,nch,chunks,stream);
        else r=a->prep.bits?multi_dispatch<true>(a,m,nch,chunks,stream):multi_dispatch<false>(a,m,nch,chunks,stream);
    }
    return result(r,e);
}
extern "C" lie_status lie_cuda_attn_gate_enqueue(const lie_cuda_attn_gate_args *a,lie_error *e) {
    lie_cuda_attn_gate_sizes s;lie_status st=lie_cuda_attn_gate_validate(a,&s,e);if (st!=LIE_OK) return st;cudaStream_t stream=(cudaStream_t)a->stream;
    cudaError_t c=cudaMemsetAsync(a->status.data,0,4,stream);if (c!=cudaSuccess) return result(c,e);
    gate<false><<<dim3(a->rows,24),64,0,stream>>>(*a,nullptr);return result(cudaGetLastError(),e);
}
extern "C" lie_status lie_cuda_attn_gate_serial_attention_enqueue(const lie_cuda_attn_gate_args *a,lie_cuda_span attention_status,lie_error *e) {
    lie_cuda_attn_gate_sizes s;lie_status st=lie_cuda_attn_gate_serial_attention_validate(a,attention_status,&s,e);
    if(st!=LIE_OK)return st;
    cudaStream_t stream=(cudaStream_t)a->stream;
    cudaError_t c=cudaMemsetAsync(a->status.data,0,4,stream);if(c!=cudaSuccess)return result(c,e);
    gate<true><<<dim3(1,24),64,0,stream>>>(*a,(const unsigned*)attention_status.data);
    return result(cudaGetLastError(),e);
}
