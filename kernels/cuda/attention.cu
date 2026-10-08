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
#include <cuda_bf16.h>
#include <math_constants.h>
#include <cstdio>
namespace {
using bf16=__nv_bfloat16;
__device__ __forceinline__ float exponential(float x) {
    float y=__fmul_rn(x,1.4426950408889634074f),z;asm("ex2.approx.f32 %0,%1;":"=f"(z):"f"(y));return z;
}
__device__ __forceinline__ float divide(float x,float y) { float z;asm("div.full.f32 %0,%1,%2;":"=f"(z):"f"(x),"f"(y));return z; }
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
// Pack the even/odd K pairs in the order consumed by kWidth4 MMA, then
// distribute rows across shared-memory banks. Folding row bit 3 also spreads
// the transposed V reads (four key rows per lane group). This is a bijection
// within each row: global/cache layout and floating-point order do not change.
template<unsigned width,bool plain=false> __device__ __forceinline__ unsigned tile_index(unsigned row,unsigned col) {
    if constexpr(plain)return row*width+(col^((row&7u)<<3));
    unsigned packed=(col&~31u)|((col&28u)>>1)|((col&2u)<<3)|(col&1u);
    return row*width+(packed^(((row^(row>>3))&7u)<<3));
}
template<unsigned width,bool plain=false> __device__ __forceinline__ unsigned tile_pair(const bf16 *tile,unsigned row,unsigned col) {
    return *(const unsigned *)(tile+tile_index<width,plain>(row,col));
}
// Original matrix loads. The plain BF16 storage/multi layout is vec8,
// perPhase1/maxPhase8; legacy/KV8 retain their packed kWidth4 sector order.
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
    unsigned a=pair(__float2bfloat16_rn(s[0][0]),__float2bfloat16_rn(s[0][1]));
    unsigned b=pair(__float2bfloat16_rn(s[0][2]),__float2bfloat16_rn(s[0][3]));
    unsigned c=pair(__float2bfloat16_rn(s[1][0]),__float2bfloat16_rn(s[1][1]));
    unsigned d=pair(__float2bfloat16_rn(s[1][2]),__float2bfloat16_rn(s[1][3]));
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
        isfinite(__bfloat162float(__ushort_as_bfloat16((unsigned short)words[i]))) &&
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
template<bool quantized> __device__ __forceinline__ void cache_tile(
        bf16 *tile,lie_cuda_span data,lie_cuda_span scales,const int *ids,
        unsigned hk,unsigned base,unsigned n,bool sparse,bool &bad) {
    // Each thread owns sixteen consecutive channels, so one lookup/scale and
    // one int8 vector load replace sixteen scalar cache/index/scale loads.
    for (unsigned group=threadIdx.x;group<64*16;group+=128) {
        unsigned row=group/16,d=(group%16)*16,ki=base+row;
        unsigned values[8]={};
        if (ki<n) {
            unsigned token=sparse?ids[ki]:ki;
            size_t at=((size_t)token*2+hk)*256+d;
            if constexpr (quantized) {
                uint4 codes=load16((const signed char*)data.data+at);
                unsigned words[4]={codes.x,codes.y,codes.z,codes.w};
                float sc=__half2float(((const __half*)scales.data)[at/32]);
                bad|=!isfinite(sc) || sc<0;
#pragma unroll
                for (unsigned j=0;j<4;++j) {
                    bf16 b[4];
#pragma unroll
                    for (unsigned k=0;k<4;++k) {
                        int code=(int)(words[j]<<(24-k*8))>>24;
                        float f=__fmul_rn(__fmul_rn((float)code+0.5f,sc),0.0078125f);
                        b[k]=__float2bfloat16_rn(f);bad|=!isfinite(__bfloat162float(b[k]));
                    }
                    values[j*2]=pair(b[0],b[1]);values[j*2+1]=pair(b[2],b[3]);
                }
            } else {
                uint4 lo=load16((const bf16*)data.data+at),hi=load16((const bf16*)data.data+at+8);
                values[0]=lo.x;values[1]=lo.y;values[2]=lo.z;values[3]=lo.w;
                values[4]=hi.x;values[5]=hi.y;values[6]=hi.z;values[7]=hi.w;
#pragma unroll
                for (unsigned j=0;j<8;++j) {
                    bad|=!isfinite(__bfloat162float(__ushort_as_bfloat16((unsigned short)values[j]))) ||
                          !isfinite(__bfloat162float(__ushort_as_bfloat16((unsigned short)(values[j]>>16))));
                }
            }
        }
#pragma unroll
        for (unsigned j=0;j<8;++j) *(unsigned *)(tile+tile_index<256>(row,d+j*2))=values[j];
    }
}
template<bool quantized,unsigned NCH,bool current_original=false> __device__ __forceinline__ void chunk_row(lie_cuda_attention_args a,unsigned n,bool sparse) {
    constexpr bool plain=current_original && !quantized;
    unsigned r=blockIdx.x,hk=blockIdx.y,c=blockIdx.z,t=threadIdx.x,w=t/32,lane=t%32,g=lane/4,u=lane%4;
    unsigned start=c*512;if (start>=n) return;
    __shared__ __align__(16) bf16 q[16*256],kv[64*256],prob[16*64];
    __shared__ float reduce[4*16],m[16],denom[16],alpha[16];
    bool bad=false;
    if constexpr(plain) {
        uint4 inputs[4];
#pragma unroll
        for(unsigned i=0;i<4;++i) {
            unsigned head=w+i*4;uint4 x=make_uint4(0,0,0,0);
            if(head<12)x=load16((const bf16*)a.q.data+((size_t)r*24+hk*12+head)*256+lane*8);
            bad|=!finite_words(x);
            inputs[i]=x;
        }
#pragma unroll
        for(unsigned sector=0;sector<2;++sector)
#pragma unroll
            for(unsigned row=0;row<2;++row) {
                unsigned i=row*2+sector;
                shared_store16(q+tile_index<256,true>(w+i*4,lane*8),inputs[i]);
            }
    } else {
        for (unsigned i=t;i<16*256;i+=128) {
            bf16 b=i/256<12?((const bf16*)a.q.data)[((size_t)r*24+hk*12)*256+i]:__float2bfloat16_rn(0);
            q[tile_index<256>(i/256,i%256)]=b;bad|=!isfinite(__bfloat162float(b));
        }
    }
    if (t<16) { m[t]=-CUDART_INF_F;denom[t]=0; }
    if (fault(a,bad)) return;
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
        } else {
            cache_tile<quantized>(kv,a.k,a.k_scales,(const int*)a.ids.data+(size_t)r*2052,hk,base,n,sparse,bad);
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
            // Packed K/V retain their preceding staging and kWidth4 mapping.
            __syncthreads();bad=false;
            cache_tile<quantized>(kv,a.v,a.v_scales,(const int*)a.ids.data+(size_t)r*2052,hk,base,n,sparse,bad);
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
#pragma unroll
        for(unsigned step=0;step<256;step+=16)q_frag[step/16]=matrix_a<256,plain>(q,step);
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
            bad|=valid && !isfinite(s[j][i]);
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
        else {
#pragma unroll
            for(unsigned j=0;j<2;++j)for(unsigned i=0;i<4;++i)
                prob[tile_index<64>(g+(i/2)*8,w*8+j*32+u*2+i%2)]=__float2bfloat16_rn(s[j][i]);
        }
        __syncthreads();
        // V was prepared before QK, as in the original input sequence.
        uint4 p_frag[4];
#pragma unroll
        for(unsigned step=0;step<64;step+=16)p_frag[step/16]=matrix_a<64,plain>(prob,step);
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
    if (t<16) bad|=!isfinite(m[t]) || !isfinite(denom[t]) || denom[t]<=0;
    if (fault(a,bad)) return;
#pragma unroll
    for (unsigned j=0;j<8;++j) for (unsigned i=0;i<4;++i) {
        unsigned h=g+(i/2)*8,d=w*8+j*32+u*2+i%2;
        if (h<12) ((float*)a.partial_o.data)[(((size_t)r*NCH+c)*24+hk*12+h)*256+d]=acc[j][i];
    }
    if (t<12) { size_t at=((size_t)r*NCH+c)*24+hk*12+t;((float*)a.partial_m.data)[at]=m[t];((float*)a.partial_l.data)[at]=denom[t]; }
}
template<bool quantized> __global__ __launch_bounds__(128) void chunks(lie_cuda_attention_args a) {
    unsigned r=blockIdx.x;if(((const unsigned*)a.plan_status.data)[r])return;
    chunk_row<quantized,5>(a,((const int*)a.counts.data)[r],((const int*)a.sparse.data)[r]!=0);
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
template<bool quantized,unsigned NCH> __global__ __launch_bounds__(128) void chunks_multi(lie_cuda_attention_args a,lie_attn_multi_device m) {
    unsigned r=blockIdx.x;if(((const unsigned*)a.plan_status.data)[r])return;
    unsigned s=(unsigned)m.sid[r],n=(unsigned)m.posr[r]+1;bool sparse=n/4>512;
    if(sparse)n=((const int*)a.counts.data)[r];
    a.k.data=lie_attn_cache(m,s,0);a.v.data=lie_attn_cache(m,s,1);
    a.k_scales.data=lie_attn_cache(m,s,2);a.v_scales.data=lie_attn_cache(m,s,3);
    chunk_row<quantized,NCH,true>(a,n,sparse);
}
template<bool quantized,unsigned NCH> __global__ __launch_bounds__(128) void merge_multi(lie_cuda_attention_args a,lie_attn_multi_device mtab) {
    unsigned r=blockIdx.x,t=threadIdx.x,h=blockIdx.y*12+t/8,d0=(t%8)*4;
    if(((const unsigned*)a.plan_status.data)[r] || ((const unsigned*)a.chunk_status.data)[r])return;
    bool active=t/8<12;unsigned n=(unsigned)mtab.posr[r]+1;
    if(n/4>512)n=((const int*)a.counts.data)[r];
    // Original gg[16], D256, four warps: each lane owns eight H32 groups.
    float maximum=-CUDART_INF_F,denom=0,o[8][4]={};bool bad=false;
    for(unsigned c=0;c<(n+511)/512;++c) {
        size_t at=((size_t)r*NCH+c)*24+h;
        float cm=active?((const float*)a.partial_m.data)[at]:-CUDART_INF_F;
        float cl=active?((const float*)a.partial_l.data)[at]:0;
        bad|=active && (!isfinite(cm) || !isfinite(cl) || cl<=0);
        bool valid=cl>0;float next=valid?fmaxf(maximum,cm):maximum;
        float x=valid?(maximum==-CUDART_INF_F?0:exponential(__fsub_rn(maximum,next))):1;
        float y=valid?exponential(__fsub_rn(cm,next)):0;
#pragma unroll
        for(unsigned j=0;j<8;++j) {
#pragma unroll
            for(unsigned i=0;i<4;++i) {
                float co=active?((const float*)a.partial_o.data)[at*256+d0+j*32+i]:0;
                bad|=active && !isfinite(co);o[j][i]=__fmaf_rn(o[j][i],x,__fmul_rn(co,y));
            }
        }
        denom=__fmaf_rn(denom,x,__fmul_rn(cl,y));maximum=next;
    }
    bad|=active && (!isfinite(denom) || denom<=0);float divisor=active?denom:1;
    bf16 out[8][4];
#pragma unroll
    for(unsigned j=0;j<8;++j) {
        if constexpr(quantized)normalize_h32(o[j],divisor);
        else {
#pragma unroll
            for(unsigned i=0;i<4;++i)o[j][i]=divide(o[j][i],divisor);
        }
#pragma unroll
        for(unsigned i=0;i<4;++i) { out[j][i]=__float2bfloat16_rn(o[j][i]);bad|=active && !isfinite(__bfloat162float(out[j][i])); }
    }
    if(__syncthreads_or(bad)) { if(!t)atomicOr((unsigned*)a.status.data,(unsigned)LIE_ATTENTION_NUMERIC);return; }
    if(active) {
#pragma unroll
        for(unsigned j=0;j<8;++j) {
#pragma unroll
            for(unsigned i=0;i<4;++i)((bf16*)a.out.data)[((size_t)r*24+h)*256+d0+j*32+i]=out[j][i];
        }
    }
}
template<bool quantized,unsigned NCH> cudaError_t multi_kernels(const lie_cuda_attn_multi_args *a,lie_attn_multi_device m,unsigned chunks,cudaStream_t stream) {
    chunks_multi<quantized,NCH><<<dim3(a->prep.rows,2,chunks),128,0,stream>>>(a->attention,m);
    cudaError_t r=cudaGetLastError();if(r!=cudaSuccess)return r;
    merge_multi<quantized,NCH><<<dim3(a->prep.rows,2),128,0,stream>>>(a->attention,m);
    return cudaGetLastError();
}
template<bool quantized> cudaError_t multi_dispatch(const lie_cuda_attn_multi_args *a,lie_attn_multi_device m,unsigned nch,unsigned chunks,cudaStream_t stream) {
    switch(nch) {
        case 1:return multi_kernels<quantized,1>(a,m,chunks,stream);
        case 2:return multi_kernels<quantized,2>(a,m,chunks,stream);
        case 3:return multi_kernels<quantized,3>(a,m,chunks,stream);
        case 4:return multi_kernels<quantized,4>(a,m,chunks,stream);
        default:return multi_kernels<quantized,5>(a,m,chunks,stream);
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
        if (flag) atomicOr((unsigned*)a.status.data,flag);
    }
}
template<bool quantized,unsigned NCH,bool QSA> __global__ __launch_bounds__(128) void chunks_storage(lie_cuda_attention_args a) {
    unsigned r=blockIdx.x;if(((const unsigned*)a.plan_status.data)[r])return;
    unsigned n=(unsigned)*(const int*)a.position.data+r+1;bool sparse=false;
    if constexpr(QSA) { sparse=n/4>512;if(sparse)n=((const int*)a.counts.data)[r]; }
    chunk_row<quantized,NCH,true>(a,n,sparse);
}
template<bool quantized,unsigned NCH,bool QSA> __global__ __launch_bounds__(128) void merge_storage(lie_cuda_attention_args a) {
    unsigned r=blockIdx.x,t=threadIdx.x,h=blockIdx.y*12+t/8,d0=(t%8)*4;
    if(((const unsigned*)a.plan_status.data)[r] || ((const unsigned*)a.chunk_status.data)[r])return;
    bool active=t/8<12;unsigned n=(unsigned)*(const int*)a.position.data+r+1;
    if constexpr(QSA) { if(n/4>512)n=((const int*)a.counts.data)[r]; }
    // Original gg[16], D256, four warps: each lane owns eight H32 groups.
    float maximum=-CUDART_INF_F,denom=0,o[8][4]={};bool bad=false;
    for(unsigned c=0;c<(n+511)/512;++c) {
        size_t at=((size_t)r*NCH+c)*24+h;
        float cm=active?((const float*)a.partial_m.data)[at]:-CUDART_INF_F;
        float cl=active?((const float*)a.partial_l.data)[at]:0;
        bad|=active && (!isfinite(cm) || !isfinite(cl) || cl<=0);
        bool valid=cl>0;float next=valid?fmaxf(maximum,cm):maximum;
        float x=valid?(maximum==-CUDART_INF_F?0:exponential(__fsub_rn(maximum,next))):1;
        float y=valid?exponential(__fsub_rn(cm,next)):0;
#pragma unroll
        for(unsigned j=0;j<8;++j) {
#pragma unroll
            for(unsigned i=0;i<4;++i) {
                float co=active?((const float*)a.partial_o.data)[at*256+d0+j*32+i]:0;
                bad|=active && !isfinite(co);o[j][i]=__fmaf_rn(o[j][i],x,__fmul_rn(co,y));
            }
        }
        denom=__fmaf_rn(denom,x,__fmul_rn(cl,y));maximum=next;
    }
    bad|=active && (!isfinite(denom) || denom<=0);float divisor=active?denom:1;
    bf16 out[8][4];
#pragma unroll
    for(unsigned j=0;j<8;++j) {
        if constexpr(quantized)normalize_h32(o[j],divisor);
        else {
#pragma unroll
            for(unsigned i=0;i<4;++i)o[j][i]=divide(o[j][i],divisor);
        }
#pragma unroll
        for(unsigned i=0;i<4;++i) { out[j][i]=__float2bfloat16_rn(o[j][i]);bad|=active && !isfinite(__bfloat162float(out[j][i])); }
    }
    if(__syncthreads_or(bad)) { if(!t)atomicOr((unsigned*)a.status.data,(unsigned)LIE_ATTENTION_NUMERIC);return; }
    if(active) {
#pragma unroll
        for(unsigned j=0;j<8;++j) {
#pragma unroll
            for(unsigned i=0;i<4;++i)((bf16*)a.out.data)[((size_t)r*24+h)*256+d0+j*32+i]=out[j][i];
        }
    }
}
template<bool quantized,unsigned NCH> cudaError_t storage_kernels(const lie_cuda_attention_args *a,unsigned chunks,cudaStream_t stream) {
    constexpr bool QSA=NCH==5;
    chunks_storage<quantized,NCH,QSA><<<dim3(a->rows,2,chunks),128,0,stream>>>(*a);
    cudaError_t r=cudaGetLastError();if(r!=cudaSuccess)return r;
    merge_storage<quantized,NCH,QSA><<<dim3(a->rows,2),128,0,stream>>>(*a);
    return cudaGetLastError();
}
template<bool quantized> cudaError_t storage_dispatch(const lie_cuda_attention_args *a,unsigned nch,unsigned chunks,cudaStream_t stream) {
    switch(nch) {
        case 1:return storage_kernels<quantized,1>(a,chunks,stream);
        case 2:return storage_kernels<quantized,2>(a,chunks,stream);
        case 3:return storage_kernels<quantized,3>(a,chunks,stream);
        case 4:return storage_kernels<quantized,4>(a,chunks,stream);
        default:return storage_kernels<quantized,5>(a,chunks,stream);
    }
}
__global__ void gate(lie_cuda_attn_gate_args a) {
    unsigned r=blockIdx.x,h=blockIdx.y,t=threadIdx.x;
    if (*(const unsigned*)a.upstream_status.data) { if (!t) atomicOr((unsigned*)a.status.data,(unsigned)LIE_ATTN_GATE_UPSTREAM);return; }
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
    if (a->bits) chunks<true><<<grid,128,0,stream>>>(*a);else chunks<false><<<grid,128,0,stream>>>(*a);
    if ((c=cudaGetLastError())!=cudaSuccess) return result(c,e);
    if (a->bits) merge<true><<<dim3(a->rows,24),64,0,stream>>>(*a);else merge<false><<<dim3(a->rows,24),64,0,stream>>>(*a);
    return result(cudaGetLastError(),e);
}
extern "C" lie_status lie_cuda_attention_storage_enqueue(const lie_cuda_attention_args *a,uint32_t capacity,lie_error *e) {
    lie_cuda_attention_sizes sizes;lie_status st=lie_cuda_attention_storage_validate(a,capacity,&sizes,e);if(st!=LIE_OK)return st;
    cudaStream_t stream=(cudaStream_t)a->stream;cudaError_t r=cudaMemsetAsync(a->status.data,0,4,stream);
    if(r==cudaSuccess) { plan_storage<<<a->rows,128,0,stream>>>(*a);r=cudaGetLastError(); }
    unsigned nch=((a->capacity<2051?a->capacity:2051)+511)/512;
    unsigned keys=a->context;if(a->capacity>2048 && keys>2051)keys=2051;
    unsigned chunks=(keys+511)/512;if(chunks>nch)chunks=nch;
    if(r==cudaSuccess)r=a->bits?storage_dispatch<true>(a,nch,chunks,stream):storage_dispatch<false>(a,nch,chunks,stream);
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
    if(r==cudaSuccess)r=a->prep.bits?multi_dispatch<true>(a,m,nch,chunks,stream):multi_dispatch<false>(a,m,nch,chunks,stream);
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
    if(r==cudaSuccess)r=a->prep.bits?multi_dispatch<true>(a,m,nch,chunks,stream):multi_dispatch<false>(a,m,nch,chunks,stream);
    return result(r,e);
}
extern "C" lie_status lie_cuda_attn_gate_enqueue(const lie_cuda_attn_gate_args *a,lie_error *e) {
    lie_cuda_attn_gate_sizes s;lie_status st=lie_cuda_attn_gate_validate(a,&s,e);if (st!=LIE_OK) return st;cudaStream_t stream=(cudaStream_t)a->stream;
    cudaError_t c=cudaMemsetAsync(a->status.data,0,4,stream);if (c!=cudaSuccess) return result(c,e);
    gate<<<dim3(a->rows,24),64,0,stream>>>(*a);return result(cudaGetLastError(),e);
}
