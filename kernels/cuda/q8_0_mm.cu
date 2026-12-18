// SPDX-License-Identifier: MIT AND Apache-2.0
// Direct Q8_0 decode/prefill matmul; optional lossless packed decode sidecar.
#include "lie/cuda_q8_0_mm.h"
#include "spark_decode_tile.cuh"
#include "spark_cluster.cuh"
#include "spark_prefill.cuh"
#include "qwen4exp_q8_decode.cuh"
#include "ds4_spark_q8_decode.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdio>
#include <cstdint>

namespace {
namespace wmma=nvcuda::wmma;
__global__ void pack_q8_decode(const uint8_t *__restrict__ raw,
    uint8_t *__restrict__ codes,uint16_t *__restrict__ scales,
    uint32_t n,uint32_t padded_n,uint32_t groups) {
    const uint32_t index=blockIdx.x*blockDim.x+threadIdx.x;
    const uint32_t row=index/8u,lane=index%8u,group=blockIdx.y;
    if(row>=padded_n)return;
    const uint64_t at=(uint64_t)group*padded_n+row;
    uint32_t value=0u;
    if(row<n) {
        const uint8_t *source=raw+((uint64_t)row*groups+group)*34u;
        const uint8_t *p=source+2u+lane*4u;
        value=(uint32_t)p[0]|((uint32_t)p[1]<<8u)|
            ((uint32_t)p[2]<<16u)|((uint32_t)p[3]<<24u);
        if(!lane)scales[at]=*reinterpret_cast<const uint16_t *>(source);
    } else if(!lane)scales[at]=0u;
    reinterpret_cast<uint32_t *>(codes+lie_q8_layout::code_block(row,group,groups,padded_n)*32u)[lane]=value;
}
constexpr int TC_BM=128,TC_BN=64,TC_BK=64,TC_WARPS=4,TC_THREADS=128;
constexpr int TC_Q8_GROUP_BYTES=36,TC_Q8_K64_ROW_BYTES=2*TC_Q8_GROUP_BYTES;
/* Match the DGX QMMF lane pipeline depth after adapting each K64 tile to two
 * original Q8_0 K32 blocks. Q8 block headers stay in their bounded padded
 * staging rows; no persistent conversion is introduced. */
constexpr int TC_STAGES=4;

/* Adapt the source algorithm, not its four-bit storage: Q8_0 has exact signed
 * integer operands and one native F16 scale per K32 group, with zero bias.
 * Decode resets the dot at each group and applies scale in output order.
 * Prefill independently rounds q*d to one BF16 operand and keeps one K chain.
 * Both consume the same original raw bytes/prefetch/register geometry. */
template<bool DECODE,int MT,class Block>
__device__ __forceinline__ void consume_q8_tile(
    lie_spark_decode::tile16<true> (&acc)[MT],const __nv_bfloat16 *x,
    Block block) {
    using Tile=lie_spark_decode::tile16<true>;
    const int lane=threadIdx.x&31;
    #pragma unroll
    for(int group=0;group<TC_BK;group+=32) {
        Tile dot[DECODE?MT:1];
        if constexpr(DECODE)
            #pragma unroll
            for(int i=0;i<MT;++i)dot[i].clear();
        #pragma unroll
        for(int kb=group;kb<group+32;kb+=16) {
            auto source=[&](int nr,int kc) {
                const uint8_t *encoded=block(nr,kc);
                if(!encoded)return 0.f;
                const float q=(float)reinterpret_cast<const int8_t*>(encoded+2u)[kc%32];
                if constexpr(DECODE)return q;
                else return q*__half2float(*reinterpret_cast<const __half*>(encoded));
            };
            const auto operand=Tile::decode_source<1>(source,kb);
            #pragma unroll
            for(int i=0;i<MT;++i) {
                uint32_t a[4];
                Tile::load_activation_swizzled(a,x+i*16*TC_BK,kb);
                if constexpr(DECODE)dot[i].multiply_fragment(a,operand);
                else acc[i].multiply_fragment(a,operand);
            }
        }
        if constexpr(DECODE)
            #pragma unroll
            for(int j=0;j<Tile::geometry::NT;++j)
                #pragma unroll
                for(int v=0;v<2;++v) {
                    const uint8_t *encoded=block(j*8+(lane&3)*2+v,group);
                    const float scale=encoded?
                        __half2float(*reinterpret_cast<const __half*>(encoded)):0.f;
                    #pragma unroll
                    for(int i=0;i<MT;++i)
                        #pragma unroll
                        for(int h=0;h<2;++h)
                            acc[i].acc[j][2*h+v]=__fmaf_rn(
                                dot[i].acc[j][2*h+v],scale,acc[i].acc[j][2*h+v]);
                }
    }
}

__device__ __forceinline__ void async_copy_16(void *destination,const void *source,
                                               int valid_bytes) {
    const unsigned shared=(unsigned)__cvta_generic_to_shared(destination);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::
        "r"(shared),"l"(source),"r"(valid_bytes) : "memory");
}

__device__ __forceinline__ void async_copy_4(void *destination,const void *source,
                                              int valid_bytes) {
    const unsigned shared=(unsigned)__cvta_generic_to_shared(destination);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::
        "r"(shared),"l"(source),"r"(valid_bytes) : "memory");
}

/* Q8_0's 34-byte blocks alternate between 4-byte alignments. Stage each
 * K32 group in a padded 36-byte row so every cp.async source/destination is
 * aligned and the final halfword never reads into the next block. */
__device__ __forceinline__ void stage_q8_group(uint8_t *destination,
    const uint8_t *source,bool valid) {
    if(!valid) {
        for(unsigned i=0;i<TC_Q8_GROUP_BYTES/4u;++i)
            reinterpret_cast<uint32_t *>(destination)[i]=0u;
        return;
    }
    const bool half_aligned=((uintptr_t)source&2u)!=0u;
    const uint8_t *payload=source+(half_aligned?2u:0u);
    uint8_t *staged_payload=destination+(half_aligned?4u:0u);
    if(half_aligned)
        *reinterpret_cast<uint16_t *>(destination+2u)=
            *reinterpret_cast<const uint16_t *>(source);
    for(unsigned chunk=0;chunk<8u;++chunk)
        async_copy_4(staged_payload+chunk*4u,payload+chunk*4u,4);
    if(!half_aligned)
        *reinterpret_cast<uint16_t *>(destination+32u)=
            *reinterpret_cast<const uint16_t *>(source+32u);
}

__device__ __forceinline__ void wait_prefetch_groups(int queued) {
    if(queued>=3)asm volatile("cp.async.wait_group 2;" ::: "memory");
    else if(queued==2)asm volatile("cp.async.wait_group 1;" ::: "memory");
    else asm volatile("cp.async.wait_group 0;" ::: "memory");
}

template<int BM,bool REGISTER=true,bool SOURCE_GROUPED=false>
__device__ __forceinline__ void queue_q8_tile(
    const __nv_bfloat16 *x,const uint8_t *weights,__nv_bfloat16 *x_destination,
    uint8_t *weight_destination,uint32_t m,uint32_t n,uint32_t k,
    uint32_t stride,uint32_t k0,uint32_t stage,int tid) {
    const uint2 origin=lie_spark_decode::dense_origin<BM,TC_BN,SOURCE_GROUPED>(m,n,k);
    for(int at=tid;at<BM*TC_BK/8;at+=TC_THREADS) {
        const uint32_t row=origin.x+(uint32_t)at/(TC_BK/8);
        const uint32_t col=k0+((uint32_t)at%(TC_BK/8))*8u;
        const bool valid=row<m&&col+7u<k;
        const __nv_bfloat16 *source=valid?x+(uint64_t)row*stride+col:x;
        async_copy_16(x_destination+lie_spark_decode::activation_at<REGISTER>(
            at/(TC_BK/8),(at%(TC_BK/8))*8),source,valid?16:0);
    }
    const uint64_t row_bytes=(uint64_t)(k/32u)*34u;
    const uint64_t tile_offset=(uint64_t)(k0/32u)*34u;
    uint8_t *weight_stage=weight_destination+
        (size_t)stage*TC_BN*TC_Q8_K64_ROW_BYTES;
    for(int at=tid;at<TC_BN*2;at+=TC_THREADS) {
        const uint32_t row=origin.y+(uint32_t)at/2u;
        const uint32_t group=(uint32_t)at%2u;
        const bool valid=row<n;
        const uint8_t *source=valid?
            weights+(uint64_t)row*row_bytes+tile_offset+group*34u:weights;
        stage_q8_group(weight_stage+(size_t)(at/2)*TC_Q8_K64_ROW_BYTES+
            group*TC_Q8_GROUP_BYTES,source,valid);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<int ROWS_PER_CTA,bool OUTPUT_F32,bool GUARDED,bool DECODE>
__global__ void q8_0_mm(const __nv_bfloat16 *__restrict__ x,
                        const uint8_t *__restrict__ weights,
                        void *__restrict__ output,
                        uint32_t m,uint32_t n,uint32_t k,uint32_t x_stride,
                        const unsigned *__restrict__ upstream) {
    if constexpr(GUARDED)if(*upstream)return;
    const uint32_t lane=threadIdx.x&31u;
    const uint32_t warp=threadIdx.x>>5u;
    const uint32_t n0=blockIdx.x*4u+warp;
    const uint32_t m0=blockIdx.y*ROWS_PER_CTA;
    const bool valid_n=n0<n;
    float accum[ROWS_PER_CTA]={};
    if(valid_n) {
        const uint64_t row_bytes=(uint64_t)(k/32u)*34u;
        const uint8_t *row=weights+(uint64_t)n0*row_bytes;
        for(uint32_t group=0;group<k/32u;++group) {
            const uint8_t *block=row+(uint64_t)group*34u;
            const float scale=__half2float(*reinterpret_cast<const __half*>(block));
            const int8_t q=reinterpret_cast<const int8_t*>(block+2u)[lane];
            const uint32_t col=group*32u+lane;
#pragma unroll
            for(uint32_t t=0;t<ROWS_PER_CTA;++t) {
                const uint32_t mr=m0+t;
                if(mr<m) {
                    const float xv=__bfloat162float(x[(uint64_t)mr*x_stride+col]);
                    if constexpr(!DECODE)accum[t]=__fmaf_rn(xv,
                        __bfloat162float(__float2bfloat16_rn((float)q*scale)),accum[t]);
                    else {
                        float dot=xv*(float)q;
                        for(int offset=16;offset;offset>>=1)
                            dot+=__shfl_down_sync(0xffffffffu,dot,offset);
                        accum[t]=__fmaf_rn(dot,scale,accum[t]);
                    }
                }
            }
        }
    }
    if constexpr(!DECODE)
        #pragma unroll
        for(uint32_t t=0;t<ROWS_PER_CTA;++t)
            for(int offset=16;offset;offset>>=1)
                accum[t]+=__shfl_down_sync(0xffffffffu,accum[t],offset);
    if(lane==0 && valid_n) {
#pragma unroll
        for(uint32_t t=0;t<ROWS_PER_CTA;++t) {
            const uint32_t mr=m0+t;
            if(mr<m) {
                const size_t at=(size_t)mr*n+n0;
                if constexpr(OUTPUT_F32)static_cast<float*>(output)[at]=accum[t];
                else static_cast<__nv_bfloat16*>(output)[at]=__float2bfloat16_rn(accum[t]);
            }
        }
    }
}

/* Original Q8 bytes are prefetched in raw K64 tiles. Explicit DECODE uses
 * integer group dots/scales; PREFILL uses one rounded BF16 operand independent
 * of BM. Only decode splits K; both retain register reuse, swizzle and L2. */
template<int BM,bool OUTPUT_F32,bool GUARDED,bool PIPELINED,bool REGISTER=true,
         bool CLUSTER=false,bool DECODE=true,bool SOURCE_GROUPED=false>
__global__ void q8_0_mm_tensorcore(const __nv_bfloat16 *__restrict__ x,
                                   const uint8_t *__restrict__ weights,
                                   void *__restrict__ output,
                                   uint32_t m,uint32_t n,uint32_t k,uint32_t x_stride,
                                   float *__restrict__ partials,uint32_t split_k,
                                   const unsigned *__restrict__ upstream) {
    if constexpr(GUARDED)if(*upstream)return;
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
    const uint2 origin=lie_spark_decode::dense_origin<BM,TC_BN,SOURCE_GROUPED>(m,n,k);
    const uint32_t m0=origin.x,n0=origin.y;
    const uint64_t row_bytes=(uint64_t)(k/32u)*34u;
    extern __shared__ __align__(32) unsigned char shared_bytes[];
    __nv_bfloat16 *sx=reinterpret_cast<__nv_bfloat16*>(shared_bytes);
    constexpr int x_stages=PIPELINED?TC_STAGES:1;
    __nv_bfloat16 *planes=sx+x_stages*BM*TC_BK;
    __nv_bfloat16 *whi=REGISTER?nullptr:planes;
    __nv_bfloat16 *wlo=REGISTER?nullptr:whi+TC_BN*TC_BK;
    __nv_bfloat16 *wlo2=REGISTER?nullptr:wlo+TC_BN*TC_BK;
    uint8_t *compressed=reinterpret_cast<uint8_t*>(planes+(REGISTER?0:3*TC_BN*TC_BK));
    __shared__ __align__(32) float staged[TC_WARPS*16*16];
    constexpr int n_tiles=TC_BN/16;
    constexpr int tiles_per_warp=(BM/16)*n_tiles/TC_WARPS;
    lie_spark_decode::tile16<REGISTER> acc[tiles_per_warp];
#pragma unroll
    for(int t=0;t<tiles_per_warp;++t)acc[t].clear();

    const uint32_t k_tiles=(k+TC_BK-1u)/TC_BK;
    const uint32_t tiles_per_slice=k_tiles/split_k;
    const uint32_t first_tile=blockIdx.z*tiles_per_slice;
    int next_tile=0,queued=0;
    if constexpr(PIPELINED) {
        while(next_tile<(int)tiles_per_slice&&queued<TC_STAGES-1) {
            const uint32_t stage=(uint32_t)next_tile%TC_STAGES;
            queue_q8_tile<BM,REGISTER,SOURCE_GROUPED>(x,weights,
                sx+(size_t)stage*BM*TC_BK,compressed,m,n,k,x_stride,
                (first_tile+(uint32_t)next_tile)*TC_BK,stage,tid);
            ++next_tile;
            ++queued;
        }
    }
    for(uint32_t local_tile=0;local_tile<tiles_per_slice;++local_tile) {
        const uint32_t tile_index=first_tile+local_tile;
        const uint32_t k0=tile_index*TC_BK;
        const uint32_t stage=PIPELINED?(local_tile%TC_STAGES):0u;
        __nv_bfloat16 *x_tile=sx+(size_t)stage*BM*TC_BK;
        if constexpr(PIPELINED) {
            wait_prefetch_groups(queued);
            __syncthreads();
        } else {
            for(int at=tid;at<BM*TC_BK;at+=TC_THREADS) {
                const uint32_t row=m0+(uint32_t)(at/TC_BK),col=k0+(uint32_t)(at%TC_BK);
                x_tile[lie_spark_decode::activation_at<REGISTER>(at/TC_BK,at%TC_BK)]=
                    (row<m&&col<k)?x[(uint64_t)row*x_stride+col]:__float2bfloat16_rn(0.f);
            }
        }
        if constexpr(!REGISTER)for(int at=tid;at<TC_BN*TC_BK;at+=TC_THREADS) {
            const uint32_t row=n0+(uint32_t)(at/TC_BK),col=k0+(uint32_t)(at%TC_BK);
            float value=0.f;
            if(row<n&&col<k) {
                const uint8_t *block;
                if constexpr(PIPELINED) {
                    const uint8_t *source=weights+(uint64_t)row*row_bytes+
                        (uint64_t)(col/32u)*34u;
                    block=compressed+(size_t)stage*TC_BN*TC_Q8_K64_ROW_BYTES+
                        (size_t)(at/TC_BK)*TC_Q8_K64_ROW_BYTES+
                        ((uint32_t)at%TC_BK/32u)*TC_Q8_GROUP_BYTES+
                        ((uintptr_t)source&2u);
                } else
                    block=weights+(uint64_t)row*row_bytes+(uint64_t)(col/32u)*34u;
                const float scale=__half2float(*reinterpret_cast<const __half*>(block));
                const int8_t q=reinterpret_cast<const int8_t*>(block+2u)[col%32u];
                value=(float)q*scale;
            }
            const __nv_bfloat16 hi=__float2bfloat16_rn(value);
            const float residual=value-__bfloat162float(hi);
            const __nv_bfloat16 lo=__float2bfloat16_rn(residual);
            const float residual2=residual-__bfloat162float(lo);
            whi[at]=hi;
            wlo[at]=lo;
            wlo2[at]=__float2bfloat16_rn(residual2);
        }
        if constexpr(PIPELINED) {
            if(next_tile<(int)tiles_per_slice) {
                const uint32_t next_stage=(uint32_t)next_tile%TC_STAGES;
                queue_q8_tile<BM,REGISTER,SOURCE_GROUPED>(x,weights,
                    sx+(size_t)next_stage*BM*TC_BK,compressed,m,n,k,x_stride,
                    (first_tile+(uint32_t)next_tile)*TC_BK,next_stage,tid);
                ++next_tile;
                ++queued;
            }
        }
        __syncthreads();
        if constexpr(REGISTER) {
                auto block=[&](int nr,int kc)->const uint8_t* {
                    const uint32_t row=n0+(uint32_t)(warp*16+nr),col=k0+(uint32_t)kc;
                    if(row>=n||col>=k)return nullptr;
                    if constexpr(PIPELINED) {
                        const uint8_t *source=weights+(uint64_t)row*row_bytes+
                            (uint64_t)(col/32u)*34u;
                        return compressed+(size_t)stage*TC_BN*TC_Q8_K64_ROW_BYTES+
                            (size_t)(warp*16+nr)*TC_Q8_K64_ROW_BYTES+
                            (kc/32)*TC_Q8_GROUP_BYTES+((uintptr_t)source&2u);
                    } else return weights+(uint64_t)row*row_bytes+(uint64_t)(col/32u)*34u;
                };
                consume_q8_tile<DECODE>(acc,x_tile,block);
        } else {
            for(int kb=0;kb<TC_BK;kb+=16) {
                for(int t=0;t<tiles_per_warp;++t) {
                    const int tile=warp+TC_WARPS*t,mi=tile/n_tiles,ni=tile%n_tiles;
                    wmma::fragment<wmma::matrix_a,16,16,16,__nv_bfloat16,wmma::row_major> a;
                    wmma::fragment<wmma::matrix_b,16,16,16,__nv_bfloat16,wmma::col_major> b0,b1,b2;
                    wmma::load_matrix_sync(a,x_tile+mi*16*TC_BK+kb,TC_BK);
                    wmma::load_matrix_sync(b0,whi+ni*16*TC_BK+kb,TC_BK);
                    wmma::load_matrix_sync(b1,wlo+ni*16*TC_BK+kb,TC_BK);
                    wmma::load_matrix_sync(b2,wlo2+ni*16*TC_BK+kb,TC_BK);
                    wmma::mma_sync(acc[t].acc,a,b0,acc[t].acc);
                    wmma::mma_sync(acc[t].acc,a,b1,acc[t].acc);
                    wmma::mma_sync(acc[t].acc,a,b2,acc[t].acc);
                }
            }
        }
        __syncthreads();
        if constexpr(PIPELINED)--queued;
    }

    if constexpr(CLUSTER) {
        static_assert(BM<=64&&REGISTER,"Cluster decode tile");
        qmm_frag::wait<0>();__syncthreads();
        float *mine=reinterpret_cast<float*>(shared_bytes);
        for(int t=0;t<tiles_per_warp;++t) {
            const int tile=warp+TC_WARPS*t,mi=tile/n_tiles,ni=tile%n_tiles;
            acc[t].store(mine+mi*16*TC_BN+ni*16,TC_BN);
        }
        lie_spark_cluster::finish_ordered<BM,TC_BN,OUTPUT_F32>(mine,output,m,n,m0,n0,split_k);
        return;
    }

    for(int t=0;t<tiles_per_warp;++t) {
        const int tile=warp+TC_WARPS*t,mi=tile/n_tiles,ni=tile%n_tiles;
        float *slot=staged+warp*16*16;
        acc[t].store(slot);
        __syncwarp();
        for(int at=lane;at<16*16;at+=32) {
            const uint32_t row=m0+(uint32_t)(mi*16+at/16);
            const uint32_t col=n0+(uint32_t)(ni*16+at%16);
            if(row<m&&col<n) {
                const size_t index=(size_t)row*n+col;
                if(partials)partials[(size_t)blockIdx.z*m*n+index]=slot[at];
                else if constexpr(OUTPUT_F32)static_cast<float*>(output)[index]=slot[at];
                else static_cast<__nv_bfloat16*>(output)[index]=__float2bfloat16_rn(slot[at]);
            }
        }
        __syncwarp();
    }
}

template<bool OUTPUT_F32,bool GUARDED>
__global__ void q8_0_mm_reduce_partials(const float *__restrict__ partials,
    void *__restrict__ output,uint64_t elements,uint32_t split_k,
    const unsigned *__restrict__ upstream) {
    if constexpr(GUARDED)if(*upstream)return;
    const uint64_t first=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
    const uint64_t stride=(uint64_t)gridDim.x*blockDim.x;
    for(uint64_t index=first;index<elements;index+=stride) {
        float value=partials[index];
        for(uint32_t part=1;part<split_k;++part)
            value+=partials[(size_t)part*elements+index];
        if constexpr(OUTPUT_F32)static_cast<float*>(output)[index]=value;
        else static_cast<__nv_bfloat16*>(output)[index]=__float2bfloat16_rn(value);
    }
}

template<int STAGES,int SPLITS>
__device__ __forceinline__ void queue_split_x_tile(
    const __nv_bfloat16 *x,const uint8_t *weights,__nv_bfloat16 *destination,
    uint8_t *weight_destination,uint32_t m,uint32_t n,uint32_t k,
    uint32_t stride,uint32_t k0,int stage,int tid) {
    const int warp=tid>>5,lane=tid&31;
    const uint32_t output_tile=(uint32_t)warp/SPLITS;
    for(int at=lane;at<16*TC_BK/8;at+=32) {
        const uint32_t row=blockIdx.y*16u+(uint32_t)at/(TC_BK/8);
        const uint32_t col=k0+((uint32_t)at%(TC_BK/8))*8u;
        const bool valid=row<m&&col+7u<k;
        const __nv_bfloat16 *source=valid?x+(uint64_t)row*stride+col:x;
        async_copy_16(destination+((size_t)warp*STAGES+(uint32_t)stage)*16*TC_BK+
            (size_t)lie_spark_decode::activation_at<true>(at/(TC_BK/8),(at%(TC_BK/8))*8),
            source,valid?16:0);
    }
    const uint32_t output_n0=blockIdx.x*(4u/SPLITS)*16u;
    uint8_t *raw=weight_destination+
        ((size_t)warp*STAGES+(uint32_t)stage)*16u*TC_Q8_K64_ROW_BYTES;
    const uint64_t row_bytes=(uint64_t)(k/32u)*34u;
    const uint64_t tile_offset=(uint64_t)(k0/32u)*34u;
    for(int at=lane;at<16*2;at+=32) {
        const uint32_t row=output_n0+output_tile*16u+(uint32_t)at/2u;
        const uint32_t group=(uint32_t)at%2u;
        const bool valid=row<n;
        const uint8_t *source=valid?
            weights+(uint64_t)row*row_bytes+tile_offset+group*34u:weights;
        stage_q8_group(raw+(size_t)(at/2)*TC_Q8_K64_ROW_BYTES+
            group*TC_Q8_GROUP_BYTES,source,valid);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

/* Decode/small-batch Q8 uses two or four independent K slices, distributed
 * across four warps over 16x16 output fragments. Its K64 tiles use the same
 * four-stage cp.async lookahead as the main path; Q8 scales remain attached
 * to each native K32 block. FP32 partials are reduced in slice order in-CTA. */
template<int SPLITS,bool OUTPUT_F32,bool GUARDED,bool PIPELINED>
__global__ void q8_0_mm_tensorcore_splitk(
    const __nv_bfloat16 *__restrict__ x,const uint8_t *__restrict__ weights,
    void *__restrict__ output,uint32_t m,uint32_t n,uint32_t k,uint32_t x_stride,
    const unsigned *__restrict__ upstream) {
    if constexpr(GUARDED)if(*upstream)return;
    static_assert(SPLITS==2||SPLITS==4,"Q8_0 local split-K uses two or four slices");
    constexpr int SM=16,SN=16,OUTPUT_TILES=TC_WARPS/SPLITS;
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
    const int split=warp%SPLITS,output_tile=warp/SPLITS;
    const uint32_t m0=blockIdx.y*SM,n0=blockIdx.x*(OUTPUT_TILES*SN);
    const uint32_t blocks_per_slice=(k/TC_BK)/SPLITS;
    const uint64_t row_bytes=(uint64_t)(k/32u)*34u;
    constexpr int x_stages=PIPELINED?TC_STAGES:1;
    extern __shared__ __align__(32) unsigned char shared_bytes[];
    __nv_bfloat16 *sx=reinterpret_cast<__nv_bfloat16*>(shared_bytes);
    const size_t x_bytes=(size_t)TC_WARPS*x_stages*SM*TC_BK*sizeof(__nv_bfloat16);
    uint8_t *raw_weights=reinterpret_cast<uint8_t*>(shared_bytes+x_bytes);
    __shared__ __align__(32) float partial[TC_WARPS*SM*SN];
    lie_spark_decode::tile16<true> acc;
    acc.clear();

    int next_tile=0,queued=0;
    if constexpr(PIPELINED) {
        while(next_tile<(int)blocks_per_slice&&queued<TC_STAGES-1) {
            const uint32_t first_k=((uint32_t)split*blocks_per_slice+
                (uint32_t)next_tile)*TC_BK;
            const uint32_t stage=(uint32_t)next_tile%TC_STAGES;
            queue_split_x_tile<x_stages,SPLITS>(x,weights,sx,raw_weights,m,n,k,x_stride,
                first_k,(int)stage,tid);
            ++next_tile;
            ++queued;
        }
    }
    for(uint32_t tile=0;tile<blocks_per_slice;++tile) {
        const uint32_t k0=((uint32_t)split*blocks_per_slice+tile)*TC_BK;
        const uint32_t stage=PIPELINED?(tile%(uint32_t)TC_STAGES):0u;
        __nv_bfloat16 *x_tile=sx+((size_t)warp*x_stages+stage)*SM*TC_BK;
        if constexpr(PIPELINED) {
            wait_prefetch_groups(queued);
            __syncthreads();
        }
        if constexpr(!PIPELINED)for(int at=lane;at<SM*TC_BK;at+=32) {
            const uint32_t row=m0+(uint32_t)at/TC_BK;
            const uint32_t col=(uint32_t)at%TC_BK;
            x_tile[lie_spark_decode::activation_at<true>(at/TC_BK,at%TC_BK)]=
                row<m?x[(uint64_t)row*x_stride+k0+col]:__float2bfloat16_rn(0.f);
        }
        if constexpr(PIPELINED)if(next_tile<(int)blocks_per_slice) {
            const uint32_t next_k=((uint32_t)split*blocks_per_slice+
                (uint32_t)next_tile)*TC_BK;
            const uint32_t next_stage=(uint32_t)next_tile%TC_STAGES;
            queue_split_x_tile<x_stages,SPLITS>(x,weights,sx,raw_weights,m,n,k,
                x_stride,next_k,(int)next_stage,tid);
            ++next_tile;
            ++queued;
        }
        __syncthreads();
        {
            auto block=[&](int nr,int kc)->const uint8_t* {
                const uint32_t row=n0+(uint32_t)output_tile*SN+(uint32_t)nr;
                if(row>=n)return nullptr;
                const uint32_t col=k0+(uint32_t)kc;
                if constexpr(PIPELINED) {
                    const uint8_t *source=weights+(uint64_t)row*row_bytes+
                        (uint64_t)(col/32u)*34u;
                    return raw_weights+((size_t)warp*x_stages+stage)*SN*
                        TC_Q8_K64_ROW_BYTES+(size_t)nr*TC_Q8_K64_ROW_BYTES+
                        (kc/32)*TC_Q8_GROUP_BYTES+((uintptr_t)source&2u);
                } else return weights+(uint64_t)row*row_bytes+(uint64_t)(col/32u)*34u;
            };
            lie_spark_decode::tile16<true> group_acc[1];group_acc[0]=acc;
            consume_q8_tile<true>(group_acc,x_tile,block);acc=group_acc[0];
        }
        __syncthreads();
        if constexpr(PIPELINED)--queued;
    }

    acc.store(partial+warp*SM*SN,SN);
    __syncthreads();
    if(warp<OUTPUT_TILES)for(int at=lane;at<SM*SN;at+=32) {
        float value=partial[(warp*SPLITS)*SM*SN+at];
#pragma unroll
        for(int split=1;split<SPLITS;++split)
            value+=partial[(warp*SPLITS+split)*SM*SN+at];
        const uint32_t row=m0+(uint32_t)at/SN;
        const uint32_t col=n0+(uint32_t)warp*SN+(uint32_t)at%SN;
        if(row<m&&col<n) {
            const size_t index=(size_t)row*n+col;
            if constexpr(OUTPUT_F32)static_cast<float*>(output)[index]=value;
            else static_cast<__nv_bfloat16*>(output)[index]=__float2bfloat16_rn(value);
        }
    }
    __syncwarp();
}

static lie_status cuda_result(cudaError_t result,lie_error *e) {
    if(result==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"Q8_0 matmul enqueue failed: %s",cudaGetErrorString(result));
    return LIE_BACKEND_FAILED;
}

template<int SPLITS,bool OUTPUT_F32,bool GUARDED,bool PIPELINED>
static lie_status launch_split_tensorcore(const lie_cuda_q8_0_mm_args *a,
    lie_cuda_span guard,const dim3 &grid,lie_error *e) {
    const size_t stages=PIPELINED?TC_STAGES:1u;
    const size_t shared=(size_t)TC_WARPS*stages*16u*TC_BK*
        sizeof(__nv_bfloat16)+(PIPELINED?
            (size_t)TC_WARPS*stages*16u*TC_Q8_K64_ROW_BYTES:0u);
    constexpr size_t static_shared=(size_t)TC_WARPS*16u*16u*sizeof(float);
    if(static_shared+shared>48u*1024u) {
        static thread_local bool configured=false;
        if(!configured) {
            const cudaError_t code=cudaFuncSetAttribute(
                q8_0_mm_tensorcore_splitk<SPLITS,OUTPUT_F32,GUARDED,PIPELINED>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,(int)shared);
            if(code!=cudaSuccess) {
                if constexpr(PIPELINED) {
                    (void)cudaGetLastError();
                    return launch_split_tensorcore<SPLITS,OUTPUT_F32,GUARDED,false>(
                        a,guard,grid,e);
                }
                return cuda_result(code,e);
            }
            configured=true;
        }
    }
    q8_0_mm_tensorcore_splitk<SPLITS,OUTPUT_F32,GUARDED,PIPELINED>
        <<<grid,TC_THREADS,shared,static_cast<cudaStream_t>(a->stream)>>>(
        static_cast<const __nv_bfloat16*>(a->x.data),
        static_cast<const uint8_t*>(a->weights.data),a->output.data,
        a->m,a->n,a->k,a->input_stride,
        GUARDED?static_cast<const unsigned*>(guard.data):nullptr);
    return cuda_result(cudaGetLastError(),e);
}

static uint32_t split_k_for(const lie_cuda_q8_0_mm_args *a) {
    if(a->mode==LIE_CUDA_QMM_PREFILL||a->n<TC_BN||a->m>128u||a->k%TC_BK)return 1u;
    const uint32_t tiles=(a->n+TC_BN-1u)/TC_BN,blocks=a->k/TC_BK;
    const uint32_t row_tiles=(a->m+15u)/16u;
    uint32_t split=1u;
    while(split<4u&&(uint64_t)row_tiles*tiles*split<160u&&
          blocks%(split*2u)==0u&&blocks/(split*2u)>=1u)
        split*=2u;
    return split;
}

/* TensorFold qmmf's K64 lane-kernel policy, adapted to original Q8_0 blocks.
 * Q8 still scales at K32 boundaries inside each K64 tile; split shape uses
 * the source's 192 CTA target, eight K64 groups per slice, and up to eight
 * slices. The legacy K32 source policy above remains independent. */
static uint32_t k64_rows_per_cta(uint32_t m) {
    return m<=16u?16u:m<=32u?32u:64u;
}

template<int BM,bool OUTPUT_F32,bool GUARDED,bool PIPELINED,bool DECODE,
         bool SOURCE_GROUPED=false>
static lie_status launch_tensorcore(const lie_cuda_q8_0_mm_args *a,
                                    lie_cuda_span guard,const dim3 &grid,
                                    lie_error *e,uint32_t split_k=1u,bool allow_cluster=true) {
    const size_t shared=(size_t)(PIPELINED?TC_STAGES:1)*BM*TC_BK*sizeof(__nv_bfloat16)+
        (PIPELINED?(size_t)TC_STAGES*TC_BN*TC_Q8_K64_ROW_BYTES:0u);
    if constexpr(BM<=64)if(allow_cluster&&split_k>1u&&split_k<=8u) {
        auto kernel=q8_0_mm_tensorcore<BM,OUTPUT_F32,GUARDED,PIPELINED,true,true,DECODE,SOURCE_GROUPED>;
        const size_t cluster_shared=shared<(size_t)BM*TC_BN*sizeof(float)?
            (size_t)BM*TC_BN*sizeof(float):shared;
        cudaLaunchConfig_t config;cudaLaunchAttribute attribute;bool eligible=false;
        cudaError_t code=lie_spark_cluster::prepare(kernel,grid,dim3(TC_THREADS),cluster_shared,
            static_cast<cudaStream_t>(a->stream),split_k,config,attribute,eligible);
        if(code!=cudaSuccess)return cuda_result(code,e);
        if(eligible)return cuda_result(cudaLaunchKernelEx(&config,kernel,
            static_cast<const __nv_bfloat16*>(a->x.data),
            static_cast<const uint8_t*>(a->weights.data),a->output.data,
            a->m,a->n,a->k,a->input_stride,static_cast<float*>(nullptr),split_k,
            GUARDED?static_cast<const unsigned*>(guard.data):nullptr),e);
    }
    if(shared>48u*1024u) {
        static thread_local bool configured=false;
        if(!configured) {
            const cudaError_t code=cudaFuncSetAttribute(
                q8_0_mm_tensorcore<BM,OUTPUT_F32,GUARDED,PIPELINED,true,false,DECODE,SOURCE_GROUPED>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,(int)shared);
            if(code!=cudaSuccess) {
                if constexpr(PIPELINED) {
                    (void)cudaGetLastError();
                    return launch_tensorcore<BM,OUTPUT_F32,GUARDED,false,DECODE,SOURCE_GROUPED>(
                        a,guard,grid,e,split_k,allow_cluster);
                }
                return cuda_result(code,e);
            }
            configured=true;
        }
    }
    q8_0_mm_tensorcore<BM,OUTPUT_F32,GUARDED,PIPELINED,true,false,DECODE,SOURCE_GROUPED><<<grid,TC_THREADS,shared,
        static_cast<cudaStream_t>(a->stream)>>>(
        static_cast<const __nv_bfloat16*>(a->x.data),
        static_cast<const uint8_t*>(a->weights.data),a->output.data,
        a->m,a->n,a->k,a->input_stride,
        split_k>1u?static_cast<float*>(a->partials.data):nullptr,split_k,
        GUARDED?static_cast<const unsigned*>(guard.data):nullptr);
    cudaError_t code=cudaGetLastError();
    if(code!=cudaSuccess)return cuda_result(code,e);
    if(split_k>1u) {
        const uint64_t elements=(uint64_t)a->m*a->n;
        constexpr uint32_t REDUCE_THREADS=256u;
        uint64_t block_count=(elements+REDUCE_THREADS-1u)/REDUCE_THREADS;
        if(block_count>2147483647u)block_count=2147483647u;
        q8_0_mm_reduce_partials<OUTPUT_F32,GUARDED>
            <<<dim3((uint32_t)block_count),REDUCE_THREADS,0,
                static_cast<cudaStream_t>(a->stream)>>>(
                static_cast<const float*>(a->partials.data),a->output.data,
                elements,split_k,
                GUARDED?static_cast<const unsigned*>(guard.data):nullptr);
        code=cudaGetLastError();
    }
    return cuda_result(code,e);
}
}

template<bool OUTPUT_F32,bool GUARDED>
static lie_status launch_wide_prefill(const lie_cuda_q8_0_mm_args *a,lie_cuda_span guard,
    const lie_cuda_q8_0_mm_sizes &sizes,lie_error *e,unsigned tile=0,bool allow_warp_reuse=true) {
    const bool aligned=a->input_stride%8u==0u&&(uintptr_t)a->x.data%16u==0u&&
        (uintptr_t)a->weights.data%4u==0u;
    const unsigned split=sizes.partials_bytes?sizes.split_k:1u;
#if defined(LIE_SPARK_Q8_WARP_REUSE) && LIE_SPARK_Q8_WARP_REUSE
    const auto fixed_shape = OUTPUT_F32
        ? a->n==640u && a->k==2560u
        : (a->n==2560u && (a->k==640u || a->k==6144u)) ||
          ((a->n==13952u || a->n==16384u) && a->k==2560u);
    if (allow_warp_reuse && !tile && a->m==2048u && aligned && split==1u && fixed_shape) {
        // Original Q8 warp geometry at 8a1e6896d. Keep the existing Q8
        // decoder and K64/K16 order, including guarded publication.
        const cudaError_t code=lie_spark_prefill::launch<lie_spark_prefill::q8_source,
            128,128,1,8,3,OUTPUT_F32,GUARDED>(a->x.data,a->weights.data,
                a->output.data,nullptr,a->m,a->n,a->k,a->input_stride,1u,
                GUARDED?static_cast<const unsigned*>(guard.data):nullptr,
                static_cast<cudaStream_t>(a->stream),true);
        return cuda_result(code,e);
    }
#endif
    (void)allow_warp_reuse;
    cudaError_t code=lie_spark_prefill::dispatch<lie_spark_prefill::q8_source,OUTPUT_F32,GUARDED>(
        tile,a->x.data,a->weights.data,a->output.data,
        split>1u?static_cast<float*>(a->partials.data):nullptr,
        a->m,a->n,a->k,a->input_stride,split,
        GUARDED?static_cast<const unsigned*>(guard.data):nullptr,
        static_cast<cudaStream_t>(a->stream),aligned);
    if(code!=cudaSuccess)return cuda_result(code,e);
    if(split>1u) {
        const uint64_t elements=(uint64_t)a->m*a->n;
        const uint64_t blocks=(elements+255u)/256u;
        q8_0_mm_reduce_partials<OUTPUT_F32,GUARDED><<<
            dim3((unsigned)(blocks>2147483647u?2147483647u:blocks)),256,0,
            static_cast<cudaStream_t>(a->stream)>>>(static_cast<const float*>(a->partials.data),
            a->output.data,elements,split,GUARDED?static_cast<const unsigned*>(guard.data):nullptr);
        code=cudaGetLastError();
    }
    return cuda_result(code,e);
}

/* Source K32 staging is independent of prefill. Retain the preceding K64
 * implementation as the numeric baseline and for the legacy local split-K
 * fallback, whose warp arrangement is distinct from source cross-CTA decode. */
template<unsigned BM,bool OUTPUT_F32,bool GUARDED,bool ASYNC_X,bool PACKED=false,unsigned GROUPS=1u>
static lie_status launch_k32_decode(const lie_cuda_q8_0_mm_args *a,lie_cuda_span guard,
    const lie_cuda_q8_0_mm_sizes &sizes,lie_error *e,bool allow_cluster) {
    using G=lie_qwen4exp_q8_decode::geometry<BM,PACKED,GROUPS>;
    const uint32_t split=sizes.partials_bytes?sizes.split_k:1u;
    const dim3 grid(sizes.grid_n,sizes.grid_m,split);
    if constexpr(BM<=64u)if(allow_cluster&&split>1u&&split<=8u) {
        auto kernel=lie_qwen4exp_q8_decode::kernel<BM,OUTPUT_F32,GUARDED,ASYNC_X,true,PACKED,GROUPS>;
        cudaLaunchConfig_t config;cudaLaunchAttribute attribute;bool eligible=false;
        cudaError_t code=lie_spark_cluster::prepare(kernel,grid,dim3(G::THREADS),G::SMEM,
            static_cast<cudaStream_t>(a->stream),split,config,attribute,eligible);
        if(code!=cudaSuccess)return cuda_result(code,e);
        if(eligible)return cuda_result(cudaLaunchKernelEx(&config,kernel,
            static_cast<const __nv_bfloat16 *>(a->x.data),
            static_cast<const uint8_t *>(a->weights.data),
            static_cast<const uint8_t *>(a->packed_codes.data),
            static_cast<const uint16_t *>(a->packed_scales.data),
            a->output.data,static_cast<float *>(nullptr),
            a->m,a->n,a->k,a->input_stride,split,
            PACKED?((a->n+63u)&~63u):0u,
            GUARDED?static_cast<const unsigned *>(guard.data):nullptr),e);
    }
    lie_qwen4exp_q8_decode::kernel<BM,OUTPUT_F32,GUARDED,ASYNC_X,false,PACKED,GROUPS><<<
        grid,G::THREADS,G::SMEM,static_cast<cudaStream_t>(a->stream)>>>(
        static_cast<const __nv_bfloat16 *>(a->x.data),static_cast<const uint8_t *>(a->weights.data),
        static_cast<const uint8_t *>(a->packed_codes.data),
        static_cast<const uint16_t *>(a->packed_scales.data),
        a->output.data,split>1u?static_cast<float *>(a->partials.data):nullptr,
        a->m,a->n,a->k,a->input_stride,split,
        PACKED?((a->n+63u)&~63u):0u,
        GUARDED?static_cast<const unsigned *>(guard.data):nullptr);
    cudaError_t code=cudaGetLastError();if(code!=cudaSuccess)return cuda_result(code,e);
    if(split>1u) {
        const uint64_t elements=(uint64_t)a->m*a->n,blocks=(elements+255u)/256u;
        q8_0_mm_reduce_partials<OUTPUT_F32,GUARDED><<<
            dim3((uint32_t)(blocks>2147483647u?2147483647u:blocks)),256,0,
            static_cast<cudaStream_t>(a->stream)>>>(static_cast<const float *>(a->partials.data),
            a->output.data,elements,split,GUARDED?static_cast<const unsigned *>(guard.data):nullptr);
        code=cudaGetLastError();
    }
    return cuda_result(code,e);
}
template<unsigned BM,bool OUTPUT_F32,bool GUARDED,bool ASYNC_X>
static lie_status launch_k32_selected(const lie_cuda_q8_0_mm_args *a,lie_cuda_span guard,
    const lie_cuda_q8_0_mm_sizes &sizes,lie_error *e,bool allow_cluster) {
#ifdef LIE_Q8_PAIRED_STAGE_CANDIDATE
    if constexpr(BM==16u) {
        const unsigned split=sizes.partials_bytes?sizes.split_k:1u;
        if(a->mode==LIE_CUDA_QMM_DECODE&&a->packed_codes.data&&
           ((a->k/32u)/split)%2u==0u)
            return launch_k32_decode<BM,OUTPUT_F32,GUARDED,ASYNC_X,true,2u>(
                a,guard,sizes,e,allow_cluster);
    }
#endif
    return a->packed_codes.data?
        launch_k32_decode<BM,OUTPUT_F32,GUARDED,ASYNC_X,true>(a,guard,sizes,e,allow_cluster):
        launch_k32_decode<BM,OUTPUT_F32,GUARDED,ASYNC_X,false>(a,guard,sizes,e,allow_cluster);
}

template<unsigned ROWS,bool OUTPUT_F32,bool GUARDED,bool PACKED=false>
static lie_status launch_ds4_q8(const lie_cuda_q8_0_mm_args *a,
    lie_cuda_span guard,unsigned warps,lie_error *e) {
    const uint64_t stride=(uint64_t)(a->k/32u)*34u;
    const auto stream=static_cast<cudaStream_t>(a->stream);
    if(warps==8u)
        lie_ds4_spark::matvec_q8_split<ROWS,OUTPUT_F32,GUARDED,PACKED><<<a->n,256,0,stream>>>(
            a->output.data,static_cast<const char *>(a->weights.data),
            static_cast<const __nv_bfloat16 *>(a->x.data),a->m,a->k,a->n,stride,
            a->input_stride,static_cast<const unsigned *>(guard.data),
            static_cast<const uint8_t *>(a->packed_codes.data),
            static_cast<const uint16_t *>(a->packed_scales.data),(a->n+63u)&~63u);
    else
        lie_ds4_spark::matvec_q8<ROWS,OUTPUT_F32,GUARDED,PACKED><<<(a->n+3u)/4u,128,0,stream>>>(
            a->output.data,static_cast<const char *>(a->weights.data),
            static_cast<const __nv_bfloat16 *>(a->x.data),a->m,a->k,a->n,stride,
            a->input_stride,static_cast<const unsigned *>(guard.data),
            static_cast<const uint8_t *>(a->packed_codes.data),
            static_cast<const uint16_t *>(a->packed_scales.data),(a->n+63u)&~63u);
    return cuda_result(cudaGetLastError(),e);
}

template<unsigned ROWS,bool OUTPUT_F32,bool GUARDED>
static lie_status launch_ds4_q8_selected(const lie_cuda_q8_0_mm_args *a,
    lie_cuda_span guard,unsigned warps,lie_error *e,bool force_raw) {
#ifdef LIE_DS4_PACKED_Q8_CANDIDATE
    if(!force_raw&&a->packed_codes.data)
        return launch_ds4_q8<ROWS,OUTPUT_F32,GUARDED,true>(a,guard,warps,e);
#else
    (void)force_raw;
#endif
    return launch_ds4_q8<ROWS,OUTPUT_F32,GUARDED,false>(a,guard,warps,e);
}

template<bool OUTPUT_F32,bool GUARDED,bool DECODE>
static lie_status enqueue(const lie_cuda_q8_0_mm_args *a,lie_cuda_span guard,lie_error *e,
    bool allow_cluster=true,bool allow_prefill=true,bool allow_k32=true,bool allow_ds4=true,
    bool force_ds4=false) {
    lie_cuda_q8_0_mm_sizes sizes;
    lie_status status=GUARDED?lie_cuda_q8_0_mm_guard_validate(a,guard,&sizes,e):
        lie_cuda_q8_0_mm_validate(a,&sizes,e);
    if(status!=LIE_OK)return status;
    if constexpr(DECODE)if(allow_k32&&allow_ds4) {
        const unsigned warps=force_ds4?lie_cuda_q8_0_mm_ds4_decode_warps(a):
            lie_cuda_q8_0_mm_ds4_decode_selected(a);
        if(warps) {
            if(a->m==1u)return launch_ds4_q8_selected<1u,OUTPUT_F32,GUARDED>(a,guard,warps,e,force_ds4);
            if(a->m==2u)return launch_ds4_q8_selected<2u,OUTPUT_F32,GUARDED>(a,guard,warps,e,force_ds4);
            if(a->m<=4u)return launch_ds4_q8_selected<4u,OUTPUT_F32,GUARDED>(a,guard,warps,e,force_ds4);
            return launch_ds4_q8_selected<8u,OUTPUT_F32,GUARDED>(a,guard,warps,e,force_ds4);
        }
    }
    if constexpr(DECODE)if(!allow_k32&&a->n>=TC_BN) {
        sizes.rows_per_cta=k64_rows_per_cta(a->m);
        sizes.grid_m=(a->m+sizes.rows_per_cta-1u)/sizes.rows_per_cta;
        uint64_t required_partials=0u;
        uint32_t split=1u;
        status=lie_cuda_q8_0_mm_k64_decode_partial_bytes(a->m,a->n,a->k,
            &required_partials,&split,e);
        if(status!=LIE_OK)return status;
        if(a->partials.data) {
            if(required_partials>a->partials.bytes) {
                if(e)std::snprintf(e->message,sizeof(e->message),
                    "K64 Q8 split-K partial loan is smaller than the DGX lane policy requires");
                return LIE_BUFFER_SMALL;
            }
            sizes.split_k=split;
            sizes.partials_bytes=required_partials;
            sizes.grid_n=(a->n+TC_BN-1u)/TC_BN;
        } else {
            /* Local split-K distributes work across four warps and supports
             * two/four slices. Larger source choices use the four-slice local
             * fallback; a caller loan enables the full up-to-eight policy. */
            if(split>4u)split=4u;
            sizes.split_k=split;
            sizes.partials_bytes=0u;
            sizes.grid_m=(a->m+15u)/16u;
            const uint32_t columns_per_cta=TC_BN/split;
            sizes.grid_n=(a->n+columns_per_cta-1u)/columns_per_cta;
        }
    }
    if constexpr(DECODE)if(allow_k32&&a->packed_codes.data&&
        !a->partials.data&&a->n>=TC_BN) {
        sizes.split_k=1u;sizes.partials_bytes=0u;
        sizes.rows_per_cta=a->m<=16u?16u:a->m<=32u?32u:64u;
        sizes.grid_m=(a->m+sizes.rows_per_cta-1u)/sizes.rows_per_cta;
        sizes.grid_n=(a->n+63u)/64u;
    }
    if constexpr(!DECODE)if(a->n>=128u&&a->k%64u==0u) {
        if(allow_prefill)return launch_wide_prefill<OUTPUT_F32,GUARDED>(a,guard,sizes,e);
        sizes.grid_n=(a->n+63u)/64u;
    }
    const dim3 grid(sizes.grid_n,sizes.grid_m);
    if(a->n>=TC_BN) {
        if constexpr(DECODE)if(allow_k32&&(a->partials.data||a->packed_codes.data||split_k_for(a)==1u)) {
            const bool async_x=a->input_stride%8u==0u&&(uintptr_t)a->x.data%16u==0u;
            if(sizes.rows_per_cta==128u)
                return async_x?launch_k32_selected<128u,OUTPUT_F32,GUARDED,true>(a,guard,sizes,e,allow_cluster):
                    launch_k32_selected<128u,OUTPUT_F32,GUARDED,false>(a,guard,sizes,e,allow_cluster);
            if(sizes.rows_per_cta==64u)
                return async_x?launch_k32_selected<64u,OUTPUT_F32,GUARDED,true>(a,guard,sizes,e,allow_cluster):
                    launch_k32_selected<64u,OUTPUT_F32,GUARDED,false>(a,guard,sizes,e,allow_cluster);
            if(sizes.rows_per_cta==32u)
                return async_x?launch_k32_selected<32u,OUTPUT_F32,GUARDED,true>(a,guard,sizes,e,allow_cluster):
                    launch_k32_selected<32u,OUTPUT_F32,GUARDED,false>(a,guard,sizes,e,allow_cluster);
            return async_x?launch_k32_selected<16u,OUTPUT_F32,GUARDED,true>(a,guard,sizes,e,allow_cluster):
                launch_k32_selected<16u,OUTPUT_F32,GUARDED,false>(a,guard,sizes,e,allow_cluster);
        }
        if constexpr(DECODE)if(!allow_k32&&sizes.partials_bytes&&sizes.split_k>1u) {
            const bool aligned=(a->input_stride%8u)==0u&&
                ((uintptr_t)a->x.data%16u)==0u&&
                ((uintptr_t)a->weights.data%4u)==0u&&a->k%TC_BK==0u;
            const dim3 split_grid(sizes.grid_n,sizes.grid_m,sizes.split_k);
            if(sizes.rows_per_cta==128u)
                return aligned?launch_tensorcore<TC_BM,OUTPUT_F32,GUARDED,true,DECODE,true>(
                    a,guard,split_grid,e,sizes.split_k,allow_cluster):
                    launch_tensorcore<TC_BM,OUTPUT_F32,GUARDED,false,DECODE,true>(
                    a,guard,split_grid,e,sizes.split_k,allow_cluster);
            if(sizes.rows_per_cta==64u)
                return aligned?launch_tensorcore<64,OUTPUT_F32,GUARDED,true,DECODE,true>(
                    a,guard,split_grid,e,sizes.split_k,allow_cluster):
                    launch_tensorcore<64,OUTPUT_F32,GUARDED,false,DECODE,true>(
                    a,guard,split_grid,e,sizes.split_k,allow_cluster);
            if(sizes.rows_per_cta==32u)
                return aligned?launch_tensorcore<32,OUTPUT_F32,GUARDED,true,DECODE,true>(
                    a,guard,split_grid,e,sizes.split_k,allow_cluster):
                    launch_tensorcore<32,OUTPUT_F32,GUARDED,false,DECODE,true>(
                    a,guard,split_grid,e,sizes.split_k,allow_cluster);
            return aligned?launch_tensorcore<16,OUTPUT_F32,GUARDED,true,DECODE,true>(
                a,guard,split_grid,e,sizes.split_k,allow_cluster):
                launch_tensorcore<16,OUTPUT_F32,GUARDED,false,DECODE,true>(
                a,guard,split_grid,e,sizes.split_k,allow_cluster);
        }
        if(sizes.partials_bytes&&sizes.split_k>1u) {
            const bool aligned=(a->input_stride%8u)==0u&&
                ((uintptr_t)a->x.data%16u)==0u&&
                ((uintptr_t)a->weights.data%4u)==0u&&a->k%TC_BK==0u;
            const dim3 split_grid(sizes.grid_n,sizes.grid_m,sizes.split_k);
            if(sizes.rows_per_cta==128u)
                return aligned?launch_tensorcore<TC_BM,OUTPUT_F32,GUARDED,true,DECODE>(
                    a,guard,split_grid,e,sizes.split_k,allow_cluster):
                    launch_tensorcore<TC_BM,OUTPUT_F32,GUARDED,false,DECODE>(
                    a,guard,split_grid,e,sizes.split_k,allow_cluster);
            if(sizes.rows_per_cta==64u)
                return aligned?launch_tensorcore<64,OUTPUT_F32,GUARDED,true,DECODE>(
                    a,guard,split_grid,e,sizes.split_k,allow_cluster):
                    launch_tensorcore<64,OUTPUT_F32,GUARDED,false,DECODE>(
                    a,guard,split_grid,e,sizes.split_k,allow_cluster);
            if(sizes.rows_per_cta==32u)
                return aligned?launch_tensorcore<32,OUTPUT_F32,GUARDED,true,DECODE>(
                    a,guard,split_grid,e,sizes.split_k,allow_cluster):
                    launch_tensorcore<32,OUTPUT_F32,GUARDED,false,DECODE>(
                    a,guard,split_grid,e,sizes.split_k,allow_cluster);
            return aligned?launch_tensorcore<16,OUTPUT_F32,GUARDED,true,DECODE>(
                a,guard,split_grid,e,sizes.split_k,allow_cluster):
                launch_tensorcore<16,OUTPUT_F32,GUARDED,false,DECODE>(
                a,guard,split_grid,e,sizes.split_k,allow_cluster);
        }
        const uint32_t split_k=DECODE&&!allow_k32?sizes.split_k:
            DECODE&&a->partials.data?sizes.split_k:split_k_for(a);
        if(split_k>1u) {
            const bool aligned=(a->input_stride%8u)==0u&&
                ((uintptr_t)a->x.data%16u)==0u&&
                ((uintptr_t)a->weights.data%4u)==0u&&a->k%TC_BK==0u;
            if(split_k==4u)
                return aligned?launch_split_tensorcore<4,OUTPUT_F32,GUARDED,true>(a,guard,grid,e):
                    launch_split_tensorcore<4,OUTPUT_F32,GUARDED,false>(a,guard,grid,e);
            return aligned?launch_split_tensorcore<2,OUTPUT_F32,GUARDED,true>(a,guard,grid,e):
                launch_split_tensorcore<2,OUTPUT_F32,GUARDED,false>(a,guard,grid,e);
        }
        const bool aligned=(a->input_stride%8u)==0u&&
            ((uintptr_t)a->x.data%16u)==0u&&
            ((uintptr_t)a->weights.data%4u)==0u&&a->k%TC_BK==0u;
        if constexpr(DECODE)if(!allow_k32) {
            /* Keep TensorFold's grouped row-band tile order for every explicit
             * K64 candidate, including BM16 and unsplit shapes. */
            if(sizes.rows_per_cta==128u)
                return aligned?launch_tensorcore<TC_BM,OUTPUT_F32,GUARDED,true,DECODE,true>(a,guard,grid,e):
                    launch_tensorcore<TC_BM,OUTPUT_F32,GUARDED,false,DECODE,true>(a,guard,grid,e);
            if(sizes.rows_per_cta==64u)
                return aligned?launch_tensorcore<64,OUTPUT_F32,GUARDED,true,DECODE,true>(a,guard,grid,e):
                    launch_tensorcore<64,OUTPUT_F32,GUARDED,false,DECODE,true>(a,guard,grid,e);
            if(sizes.rows_per_cta==32u)
                return aligned?launch_tensorcore<32,OUTPUT_F32,GUARDED,true,DECODE,true>(a,guard,grid,e):
                    launch_tensorcore<32,OUTPUT_F32,GUARDED,false,DECODE,true>(a,guard,grid,e);
            return aligned?launch_tensorcore<16,OUTPUT_F32,GUARDED,true,DECODE,true>(a,guard,grid,e):
                launch_tensorcore<16,OUTPUT_F32,GUARDED,false,DECODE,true>(a,guard,grid,e);
        }
        if(sizes.rows_per_cta==128u)
            status=aligned?launch_tensorcore<TC_BM,OUTPUT_F32,GUARDED,true,DECODE>(a,guard,grid,e):
                launch_tensorcore<TC_BM,OUTPUT_F32,GUARDED,false,DECODE>(a,guard,grid,e);
        else if(sizes.rows_per_cta==64u)
            status=aligned?launch_tensorcore<64,OUTPUT_F32,GUARDED,true,DECODE>(a,guard,grid,e):
                launch_tensorcore<64,OUTPUT_F32,GUARDED,false,DECODE>(a,guard,grid,e);
        else if(sizes.rows_per_cta==32u)
            status=aligned?launch_tensorcore<32,OUTPUT_F32,GUARDED,true,DECODE>(a,guard,grid,e):
                launch_tensorcore<32,OUTPUT_F32,GUARDED,false,DECODE>(a,guard,grid,e);
        else
            status=aligned?launch_tensorcore<16,OUTPUT_F32,GUARDED,true,DECODE>(a,guard,grid,e):
                launch_tensorcore<16,OUTPUT_F32,GUARDED,false,DECODE>(a,guard,grid,e);
        return status;
    } else if(sizes.rows_per_cta==16u)
        q8_0_mm<16,OUTPUT_F32,GUARDED,DECODE><<<grid,128,0,static_cast<cudaStream_t>(a->stream)>>>(
            static_cast<const __nv_bfloat16*>(a->x.data),
            static_cast<const uint8_t*>(a->weights.data),a->output.data,
            a->m,a->n,a->k,a->input_stride,
            GUARDED?static_cast<const unsigned*>(guard.data):nullptr);
    else
        q8_0_mm<4,OUTPUT_F32,GUARDED,DECODE><<<grid,128,0,static_cast<cudaStream_t>(a->stream)>>>(
            static_cast<const __nv_bfloat16*>(a->x.data),
            static_cast<const uint8_t*>(a->weights.data),a->output.data,
            a->m,a->n,a->k,a->input_stride,
            GUARDED?static_cast<const unsigned*>(guard.data):nullptr);
    return cuda_result(cudaGetLastError(),e);
}

template<bool OUTPUT_F32,bool GUARDED>
static lie_status enqueue_mode(const lie_cuda_q8_0_mm_args *a,lie_cuda_span guard,
    lie_error *e,bool allow_cluster=true,bool allow_prefill=true) {
    if(a->mode==LIE_CUDA_QMM_PREFILL)
        return enqueue<OUTPUT_F32,GUARDED,false>(a,guard,e,allow_cluster,allow_prefill);
    return enqueue<OUTPUT_F32,GUARDED,true>(a,guard,e,allow_cluster,allow_prefill);
}
extern "C" lie_status lie_cuda_q8_0_pack_enqueue(lie_cuda_span raw,uint32_t n,uint32_t k,
    lie_cuda_span codes,lie_cuda_span scales,void *stream,lie_error *e) {
    lie_cuda_q8_0_pack_sizes sizes;
    lie_status s=lie_cuda_q8_0_pack_plan(n,k,&sizes,e);
    if(s!=LIE_OK)return s;
    const uint64_t raw_bytes=(uint64_t)n*(k/32u)*34u;
    const uintptr_t r=(uintptr_t)raw.data,c=(uintptr_t)codes.data,t=(uintptr_t)scales.data;
    if(!stream||!r||!c||!t||r%2u||c%16u||t%16u||
       raw.bytes<raw_bytes||codes.bytes<sizes.code_bytes||
       scales.bytes<sizes.scale_bytes||
       raw_bytes>UINTPTR_MAX-r||sizes.code_bytes>UINTPTR_MAX-c||
       sizes.scale_bytes>UINTPTR_MAX-t||
       (r<c+sizes.code_bytes&&c<r+raw_bytes)||
       (r<t+sizes.scale_bytes&&t<r+raw_bytes)||
       (c<t+sizes.scale_bytes&&t<c+sizes.code_bytes)) {
        if(e)std::snprintf(e->message,sizeof(e->message),
            "Invalid Q8_0 packed decode source or destination loans");
        return LIE_INVALID;
    }
    const dim3 grid((uint32_t)(((uint64_t)sizes.padded_n*8u+255u)/256u),k/32u);
    pack_q8_decode<<<grid,256,0,static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t *>(raw.data),static_cast<uint8_t *>(codes.data),
        static_cast<uint16_t *>(scales.data),n,sizes.padded_n,k/32u);
    return cuda_result(cudaGetLastError(),e);
}

extern "C" lie_status lie_cuda_q8_0_mm_enqueue(const lie_cuda_q8_0_mm_args *a,lie_error *e) {
    if(!a)return LIE_INVALID;
    return a->output_f32?enqueue_mode<true,false>(a,{0},e):enqueue_mode<false,false>(a,{0},e);
}
extern "C" lie_status lie_cuda_q8_0_mm_guarded_enqueue(const lie_cuda_q8_0_mm_args *a,
    lie_cuda_span guard,lie_error *e) {
    if(!a)return LIE_INVALID;
    return a->output_f32?enqueue_mode<true,true>(a,guard,e):enqueue_mode<false,true>(a,guard,e);
}

extern "C" lie_status lie_cuda_q8_0_mm_k64_decode_enqueue(
    const lie_cuda_q8_0_mm_args *a,lie_error *e) {
    if(!a||a->mode!=LIE_CUDA_QMM_DECODE)return LIE_INVALID;
    return a->output_f32?enqueue<true,false,true>(a,{0},e,true,false,false):
        enqueue<false,false,true>(a,{0},e,true,false,false);
}

extern "C" lie_status lie_cuda_q8_0_mm_k64_decode_guarded_enqueue(
    const lie_cuda_q8_0_mm_args *a,lie_cuda_span guard,lie_error *e) {
    if(!a||a->mode!=LIE_CUDA_QMM_DECODE)return LIE_INVALID;
    return a->output_f32?enqueue<true,true,true>(a,guard,e,true,false,false):
        enqueue<false,true,true>(a,guard,e,true,false,false);
}

#ifdef LIE_CUDA_NUMERIC_TESTS
namespace {
__global__ void signed_pair_oracle(uint32_t *out) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<65536u)out[i]=lie_q8_bf16::pair((uint16_t)i);
}
}
extern "C" cudaError_t lie_test_q8_signed_pairs(uint32_t *out,void *stream) {
    signed_pair_oracle<<<256,256,0,(cudaStream_t)stream>>>(out);
    return cudaGetLastError();
}
// Source DS4 arithmetic over losslessly packed Q8 planes. Qualification entry
// only; the accepted phase/shape selector remains unchanged until measured.
template<bool F32,bool GUARDED>
static lie_status packed_ds4_test(const lie_cuda_q8_0_mm_args *a,
    lie_cuda_span guard,lie_error *e) {
    lie_cuda_q8_0_mm_sizes sizes;
    lie_status s=GUARDED?lie_cuda_q8_0_mm_guard_validate(a,guard,&sizes,e):
        lie_cuda_q8_0_mm_validate(a,&sizes,e);
    if(s!=LIE_OK)return s;
    const unsigned warps=lie_cuda_q8_0_mm_ds4_decode_warps(a);
    if(!warps||!a->packed_codes.data||!a->packed_scales.data)return LIE_INVALID;
    if(a->m==1u)return launch_ds4_q8<1u,F32,GUARDED,true>(a,guard,warps,e);
    if(a->m==2u)return launch_ds4_q8<2u,F32,GUARDED,true>(a,guard,warps,e);
    if(a->m<=4u)return launch_ds4_q8<4u,F32,GUARDED,true>(a,guard,warps,e);
    return launch_ds4_q8<8u,F32,GUARDED,true>(a,guard,warps,e);
}
extern "C" lie_status lie_test_q8_0_mm_ds4_packed_enqueue(
    const lie_cuda_q8_0_mm_args *a,lie_cuda_span guard,lie_error *e) {
    if(!a)return LIE_INVALID;
    if(guard.data)return a->output_f32?packed_ds4_test<true,true>(a,guard,e):
        packed_ds4_test<false,true>(a,guard,e);
    return a->output_f32?packed_ds4_test<true,false>(a,guard,e):
        packed_ds4_test<false,false>(a,guard,e);
}
extern "C" lie_status lie_test_q8_0_mm_ds4_enqueue(
    const lie_cuda_q8_0_mm_args *a,lie_cuda_span guard,lie_error *e) {
    if(!a||a->mode!=LIE_CUDA_QMM_DECODE)return LIE_INVALID;
    if(guard.data)return a->output_f32?enqueue<true,true,true>(a,guard,e,true,true,true,true,true):
        enqueue<false,true,true>(a,guard,e,true,true,true,true,true);
    return a->output_f32?enqueue<true,false,true>(a,guard,e,true,true,true,true,true):
        enqueue<false,false,true>(a,guard,e,true,true,true,true,true);
}
extern "C" lie_status lie_test_q8_0_mm_spark_enqueue(
    const lie_cuda_q8_0_mm_args *a,lie_cuda_span guard,lie_error *e) {
    if(!a)return LIE_INVALID;
    if(a->mode==LIE_CUDA_QMM_PREFILL) {
        if(guard.data)return a->output_f32?enqueue<true,true,false>(a,guard,e):
            enqueue<false,true,false>(a,guard,e);
        return a->output_f32?enqueue<true,false,false>(a,guard,e):
            enqueue<false,false,false>(a,guard,e);
    }
    if(guard.data)return a->output_f32?enqueue<true,true,true>(a,guard,e,true,true,true,false):
        enqueue<false,true,true>(a,guard,e,true,true,true,false);
    return a->output_f32?enqueue<true,false,true>(a,guard,e,true,true,true,false):
        enqueue<false,false,true>(a,guard,e,true,true,true,false);
}
extern "C" lie_status lie_test_q8_0_mm_legacy_decode_enqueue(
    const lie_cuda_q8_0_mm_args *a,lie_cuda_span guard,lie_error *e) {
    if(!a||a->mode!=LIE_CUDA_QMM_DECODE)return LIE_INVALID;
    if(guard.data)return a->output_f32?enqueue<true,true,true>(a,guard,e,true,true,false):
        enqueue<false,true,true>(a,guard,e,true,true,false);
    return a->output_f32?enqueue<true,false,true>(a,guard,e,true,true,false):
        enqueue<false,false,true>(a,guard,e,true,true,false);
}

extern "C" lie_status lie_test_q8_0_mm_legacy_prefill_enqueue(
    const lie_cuda_q8_0_mm_args *a,lie_cuda_span guard,lie_error *e) {
    if(!a)return LIE_INVALID;
    if(guard.data)return a->output_f32?enqueue_mode<true,true>(a,guard,e,true,false):
        enqueue_mode<false,true>(a,guard,e,true,false);
    return a->output_f32?enqueue_mode<true,false>(a,guard,e,true,false):
        enqueue_mode<false,false>(a,guard,e,true,false);
}
extern "C" lie_status lie_test_q8_0_mm_prefill_tile_enqueue(
    const lie_cuda_q8_0_mm_args *a,lie_cuda_span guard,unsigned tile,lie_error *e) {
    lie_cuda_q8_0_mm_sizes sizes;
    if(!a||tile>=LIE_SPARK_PREFILL_SHAPES||a->k%64u)return LIE_INVALID;
    lie_status st=guard.data?lie_cuda_q8_0_mm_guard_validate(a,guard,&sizes,e):
        lie_cuda_q8_0_mm_validate(a,&sizes,e);
    if(st!=LIE_OK)return st;
    if(guard.data)return a->output_f32?launch_wide_prefill<true,true>(a,guard,sizes,e,tile,false):
        launch_wide_prefill<false,true>(a,guard,sizes,e,tile,false);
    return a->output_f32?launch_wide_prefill<true,false>(a,guard,sizes,e,tile,false):
        launch_wide_prefill<false,false>(a,guard,sizes,e,tile,false);
}
extern "C" lie_status lie_test_q8_0_mm_buffered_enqueue(
    const lie_cuda_q8_0_mm_args *a,lie_cuda_span guard,lie_error *e) {
    if(!a)return LIE_INVALID;
    if(guard.data)return a->output_f32?enqueue_mode<true,true>(a,guard,e,false):enqueue_mode<false,true>(a,guard,e,false);
    return a->output_f32?enqueue_mode<true,false>(a,guard,e,false):enqueue_mode<false,false>(a,guard,e,false);
}
#endif
