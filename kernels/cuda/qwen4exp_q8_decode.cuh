// SPDX-License-Identifier: MIT AND Apache-2.0
// Original-Q8 encoding adaptation of feature/dgx-spark@89eb38d9 qmm_decode.cu.
// Numerical source: TensorFold17c73e189f5e6a5304cda7ea37f086f9c49b4788.
// Retain third_party/tensorfold-v061-path/{LICENSE,NOTICE}, TensorFold-LICENSE.
// Four K32 stages, swizzled activations, register MMA and direct epilogues.
// Raw GGUF Q8_0 remains resident for prefill; optional decode planes retain
// exact signed codes and separate native F16 K32 scales.
#pragma once
#include "qmm_frag.cuh"
#include "q8_decode_layout.cuh"
#include "q8_bf16_pair.cuh"
#include "bf16_vector.cuh"
#include <cooperative_groups.h>

namespace lie_qwen4exp_q8_decode {
using B=__nv_bfloat16;
template<unsigned BM,bool PACKED=false,unsigned GROUPS=1u> struct geometry {
    static constexpr unsigned K=32u,N=64u,THREADS=128u,STAGES=4u;
    static constexpr unsigned MT=BM/16u,NT=2u,X=BM*K*sizeof(B);
    static constexpr unsigned RAW_ROW=36u,W=PACKED?N*34u:N*RAW_ROW,GROUP_BYTES=X+W,STAGE=GROUPS*GROUP_BYTES;
    static constexpr unsigned PARTIALS=MT*NT*4u*THREADS*sizeof(float);
    static constexpr unsigned SMEM=STAGES*STAGE>PARTIALS?STAGES*STAGE:PARTIALS;
};

/* Both global endpoints and shared destinations of cp.async must meet its
 * width alignment. Half-aligned Q8 payloads are copied exactly, without
 * widening into an adjacent block or outside the original weight loan. The
 * shared36-byte row has a dynamic0/2-byte header offset; its32-byte bulk copy
 * is always asynchronous. One bounded U16 copies the remaining native half. */
__device__ __forceinline__ unsigned short load_half(const uint8_t *p) {
    unsigned short v;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0,[%1];"
        :"=h"(v):"l"(p):"memory");return v;
}

template<unsigned BM,bool ASYNC_X,bool PACKED>
__device__ __forceinline__ void load_stage(unsigned char *p,const B *x,
    const uint8_t *weights,const uint8_t *codes,const uint16_t *scales,
    unsigned padded_n,unsigned m,unsigned n,unsigned k,unsigned stride,
    unsigned m0,unsigned n0,unsigned group,unsigned tid) {
    using G=geometry<BM,PACKED>;
    if constexpr(ASYNC_X) {
        for(unsigned c=tid;c<BM*4u;c+=G::THREADS) {
            const unsigned row=c/4u,ch=c%4u;
            const unsigned safe=m0+row<m?m0+row:m-1u;
            qmm_frag::cp16z(p+row*64u+qmm_frag::swz<4>((int)row,(int)ch)*16u,
                x+(uint64_t)safe*stride+group*32u+ch*8u,m0+row<m);
        }
    } else {
        B *sx=reinterpret_cast<B *>(p);
        for(unsigned c=tid;c<BM*32u;c+=G::THREADS) {
            const unsigned row=c/32u,col=c%32u;
            const unsigned at=row*32u+((col/8u)^(row%4u))*8u+col%8u;
            sx[at]=m0+row<m?x[(uint64_t)(m0+row)*stride+group*32u+col]:__float2bfloat16_rn(0.f);
        }
    }
    unsigned char *raw=p+G::X;
    if constexpr(PACKED) {
        const uint8_t *source=codes+lie_q8_layout::code_block(n0,group,k/32u,padded_n)*32u;
        for(unsigned c=tid;c<G::N*2u;c+=G::THREADS)
            qmm_frag::cp16(raw+c*16u,source+c*16u);
        const uint8_t *source_scales=reinterpret_cast<const uint8_t *>(
            scales+(uint64_t)group*padded_n+n0);
        for(unsigned c=tid;c<G::N/8u;c+=G::THREADS)
            qmm_frag::cp16(raw+G::N*32u+c*16u,source_scales+c*16u);
        qmm_frag::commit();
        return;
    }
    const uint64_t row_bytes=(uint64_t)(k/32u)*34u;
    for(unsigned c=tid;c<G::N*8u;c+=G::THREADS) {
        const unsigned row=c/8u,word=c%8u;
        unsigned char *dst=raw+row*G::RAW_ROW;
        if(n0+row>=n) {
            reinterpret_cast<uint32_t *>(dst)[word]=0u;
            if(!word)reinterpret_cast<uint32_t *>(dst)[8]=0u;
            continue;
        }
        const uint8_t *block=weights+(uint64_t)(n0+row)*row_bytes+(uint64_t)group*34u;
        const unsigned offset=(uintptr_t)block&2u;
        // Aligned blocks copy bytes0..31 plus a bounded trailing half. A
        // half-aligned block places its header at+2 and copies payload bytes
        // 2..33 at+4. Every asynchronous source/destination is now aligned4,
        // with no neighboring-block read or persistent weight transformation.
        if(!word) {
            const unsigned short tail=load_half(block+(offset?0u:32u));
            *reinterpret_cast<unsigned short *>(dst+(offset?2u:32u))=tail;
        }
        const uint8_t *src=block+(offset?2u:0u)+word*4u;
        void *target=dst+(offset?4u:0u)+word*4u;
        const bool vector16=!(((uintptr_t)(block+(offset?2u:0u))|
            (uintptr_t)(dst+(offset?4u:0u)))&15u);
        if(vector16) {
            if(!(word&3u))qmm_frag::cp16(target,src);
        } else qmm_frag::cp4(target,src);
    }
    qmm_frag::commit();
}

/* Source12MiB row bands apply to all BM shapes, with64-bit flattening. */
template<unsigned BM>
__device__ __forceinline__ uint2 origin(unsigned m,unsigned n,unsigned k) {
    const unsigned rows=(m+BM-1u)/BM,cols=(n+63u)/64u;
    const uint64_t budget=(12ull<<20)/((uint64_t)BM*k*2u);
    const unsigned band_rows=budget<1u?1u:budget<rows?(unsigned)budget:rows;
    const uint64_t band=(uint64_t)band_rows*cols;
    const uint64_t flat=(uint64_t)blockIdx.y*gridDim.x+blockIdx.x;
    const unsigned first=(unsigned)(flat/band)*band_rows;
    const uint64_t offset=flat%band;
    const unsigned height=band_rows<rows-first?band_rows:rows-first;
    return make_uint2((first+(unsigned)(offset%height))*BM,(unsigned)(offset/height)*64u);
}

template<unsigned BM,bool F32,bool GUARDED,bool ASYNC_X,bool CLUSTER,bool PACKED=false,unsigned GROUPS=1u>
__global__ void __launch_bounds__(128) kernel(const B *__restrict__ x,
    const uint8_t *__restrict__ weights,const uint8_t *__restrict__ codes,
    const uint16_t *__restrict__ scales,void *__restrict__ out,float *__restrict__ partials,
    unsigned m,unsigned n,unsigned k,unsigned stride,unsigned split_k,
    unsigned padded_n,const unsigned *__restrict__ guard) {
    if constexpr(GUARDED)if(*guard)return;
    using G=geometry<BM,PACKED,GROUPS>;
    extern __shared__ __align__(128) unsigned char buffer[];
    const unsigned tid=threadIdx.x,lane=tid&31u,warp=tid>>5u;
    const uint2 at=origin<BM>(m,n,k);
    const unsigned m0=at.x,n0=at.y,slice=blockIdx.z;
    const unsigned per=(k/32u)/split_k,first=slice*per;
    const unsigned iterations=per/GROUPS;
    float acc[G::MT][G::NT][4]={};
    // Pair independent K32 groups in one stage. Each group keeps its own
    // scale and original MMA/FMA order. Two commits per paired stage stay
    // within the hardware's eight outstanding cp.async groups.
    #pragma unroll
    for(unsigned s=0;s<G::STAGES-1u;++s) {
        #pragma unroll
        for(unsigned g=0;g<GROUPS;++g) {
            if(s<iterations)load_stage<BM,ASYNC_X,PACKED>(
                buffer+s*G::STAGE+g*G::GROUP_BYTES,x,weights,codes,scales,
                padded_n,m,n,k,stride,m0,n0,first+s*GROUPS+g,tid);
            else qmm_frag::commit();
        }
    }
    for(unsigned it=0;it<iterations;++it) {
        qmm_frag::wait<(G::STAGES-2u)*GROUPS>();__syncthreads();
        const unsigned next=it+G::STAGES-1u;
        #pragma unroll
        for(unsigned g=0;g<GROUPS;++g) {
            if(next<iterations)load_stage<BM,ASYNC_X,PACKED>(
                buffer+(next%G::STAGES)*G::STAGE+g*G::GROUP_BYTES,x,weights,
                codes,scales,padded_n,m,n,k,stride,m0,n0,first+next*GROUPS+g,tid);
            else qmm_frag::commit();
        }
        #pragma unroll
        for(unsigned g=0;g<GROUPS;++g) {
        const unsigned group=first+it*GROUPS+g;
        const unsigned char *p=buffer+(it%G::STAGES)*G::STAGE+g*G::GROUP_BYTES;
        const unsigned char *raw=p+G::X;
        const uint64_t row_bytes=(uint64_t)(k/32u)*34u;
        float dot[G::MT][G::NT][4];
        #pragma unroll
        for(unsigned kt=0;kt<2u;++kt) {
            uint32_t a[G::MT][4];
            #pragma unroll
            for(unsigned i=0;i<G::MT;++i) {
                const unsigned row=i*16u+(lane&7u)+((lane>>3u)&1u)*8u;
                const unsigned ch=kt*2u+(lane>>4u);
                qmm_frag::ldmatrix4(a[i],p+row*64u+qmm_frag::swz<4>((int)row,(int)ch)*16u);
            }
            #pragma unroll
            for(unsigned j=0;j<G::NT;++j) {
                const unsigned row=warp*16u+j*8u+(lane>>2u);
                const unsigned offset=PACKED?0u:n0+row<n?
                    (uintptr_t)(weights+(uint64_t)(n0+row)*row_bytes+
                    (uint64_t)group*34u)&2u:0u;
                const int8_t *v=PACKED?
                    reinterpret_cast<const int8_t *>(raw+row*32u+kt*16u+(lane&3u)*2u):
                    reinterpret_cast<const int8_t *>(raw+row*G::RAW_ROW+offset+2u+
                    kt*16u+(lane&3u)*2u);
#ifdef LIE_Q8_NATIVE_PAIR_CANDIDATE
                // Staged rows, offsets and lane pairs are all half aligned.
                // Source pair construction adapts to full signed Q8 values.
                const uint32_t b0=lie_q8_bf16::pair(*reinterpret_cast<const uint16_t *>(v));
                const uint32_t b1=lie_q8_bf16::pair(*reinterpret_cast<const uint16_t *>(v+8));
#else
                const uint32_t b0=lie_bf16_vector::pack_pair((float)v[0],(float)v[1]);
                const uint32_t b1=lie_bf16_vector::pack_pair((float)v[8],(float)v[9]);
#endif
                #pragma unroll
                for(unsigned i=0;i<G::MT;++i) {
                    if(!kt)qmm_frag::mma0(dot[i][j],a[i],b0,b1);
                    else qmm_frag::mma(dot[i][j],a[i],b0,b1);
                }
            }
        }
        #pragma unroll
        for(unsigned j=0;j<G::NT;++j) {
            const unsigned col=warp*16u+j*8u+(lane&3u)*2u;
            float scale[2];
            #pragma unroll
            for(unsigned e=0;e<2u;++e) {
                if constexpr(PACKED)
                    scale[e]=__half2float(*reinterpret_cast<const __half *>(
                        raw+G::N*32u+(col+e)*2u));
                else {
                    const unsigned offset=n0+col+e<n?(uintptr_t)(weights+(uint64_t)(n0+col+e)*row_bytes+
                        (uint64_t)group*34u)&2u:0u;
                    scale[e]=__half2float(*reinterpret_cast<const __half *>(raw+(col+e)*G::RAW_ROW+offset));
                }
            }
            const float scale0=scale[0],scale1=scale[1];
            #pragma unroll
            for(unsigned i=0;i<G::MT;++i)
                #pragma unroll
                for(unsigned e=0;e<4u;++e)
                    acc[i][j][e]=__fmaf_rn(dot[i][j][e],e&1u?scale1:scale0,acc[i][j][e]);
        }
        }
    }
    qmm_frag::wait<0>();__syncthreads();
    if constexpr(CLUSTER) {
#if __CUDA_ARCH__ < 900
        __trap();
#else
        auto cluster=cooperative_groups::this_cluster();
        float *mine=reinterpret_cast<float *>(buffer);
        if(slice)
            #pragma unroll
            for(unsigned i=0;i<G::MT;++i)
                #pragma unroll
                for(unsigned j=0;j<G::NT;++j)
                    #pragma unroll
                    for(unsigned e=0;e<4u;++e)mine[((i*G::NT+j)*4u+e)*G::THREADS+tid]=acc[i][j][e];
        cluster.sync();
        if(!slice)for(unsigned peer=1;peer<split_k;++peer) {
            const float *other=cluster.map_shared_rank(mine,peer);
            #pragma unroll
            for(unsigned i=0;i<G::MT;++i)
                #pragma unroll
                for(unsigned j=0;j<G::NT;++j)
                    #pragma unroll
                    for(unsigned e=0;e<4u;++e)acc[i][j][e]+=other[((i*G::NT+j)*4u+e)*G::THREADS+tid];
        }
        cluster.sync();if(slice)return;
#endif
    }
    #pragma unroll
    for(unsigned i=0;i<G::MT;++i)
        #pragma unroll
        for(unsigned j=0;j<G::NT;++j)
            #pragma unroll
            for(unsigned h=0;h<2u;++h) {
                const unsigned row=m0+i*16u+(lane>>2u)+h*8u;
                const unsigned col=n0+warp*16u+j*8u+(lane&3u)*2u;
                if(row>=m||col>=n)continue;
                const float v0=acc[i][j][2u*h],v1=acc[i][j][2u*h+1u];
                const uint64_t index=(uint64_t)row*n+col;
                if(partials&&!CLUSTER) {
                    float *dst=partials+(uint64_t)slice*m*n+index;
                    dst[0]=v0;if(col+1u<n)dst[1]=v1;
                } else if constexpr(F32) {
                    float *dst=static_cast<float *>(out)+index;
                    dst[0]=v0;if(col+1u<n)dst[1]=v1;
                } else {
                    B *dst=static_cast<B *>(out)+index;
                    if(col+1u<n)lie_bf16_vector::store2(dst,lie_bf16_vector::pack_pair(v0,v1));
                    else *dst=__float2bfloat16_rn(v0);
                }
            }
}
}
