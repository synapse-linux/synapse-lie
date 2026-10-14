// SPDX-License-Identifier: MIT AND Apache-2.0
// CUDA execution of original Antirez IQ2_XXS/Q2_K expert bytes or optional
// lossless 32-row sidecars for prefill and decode. Original resident bytes
// remain available for fallback. The IQ2 codebook is hash-verified upstream.
#include "lie/cuda_qwen4exp_q2_experts.h"
#include "lie/cuda_kernel_setup.h"
#include "experts.cuh"
#include "spark_decode_tile.cuh"
#include "qwen4exp_quant_tile.cuh"
#include "cuda_spark_prefill_policy.h"
#include "qwen4exp_iq2xxs_grid.cuh"
#include "qwen4exp_expert_decode.cuh"
#include "ds4_spark_moe_decode.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <type_traits>

extern "C" uint32_t lie_cuda_qwen4exp_shared_q8_vector_enabled(void) {
#ifdef LIE_DS4_SHARED_Q8_VECTOR_CANDIDATE
    return 1u;
#else
    return 0u;
#endif
}

namespace {
constexpr int PREFILL_M=16,PREFILL_N=64,PREFILL_K=64,PREFILL_WARPS=4,PREFILL_THREADS=128;
constexpr int PREFILL_STAGES=3;
constexpr int PREFILL_WEIGHT_STAGES=2,PREFILL_WEIGHT_STRIDE=88;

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

__device__ __forceinline__ void wait_route_x_groups(int queued) {
    if(queued>=3)asm volatile("cp.async.wait_group 2;" ::: "memory");
    else if(queued==2)asm volatile("cp.async.wait_group 1;" ::: "memory");
    else asm volatile("cp.async.wait_group 0;" ::: "memory");
}

template<int BM=PREFILL_M,int THREADS=PREFILL_THREADS>
__device__ __forceinline__ void queue_route_x_tile_uncommitted(
    const __nv_bfloat16 *x,__nv_bfloat16 *destination,const uint32_t *route,
    const uint32_t *active,uint32_t logical_k,uint32_t input_stride,
    uint32_t top_k,uint32_t input_per_route,uint32_t k0,int tid) {
    for(int at=tid;at<BM*PREFILL_K/8;at+=THREADS) {
        const uint32_t r=(uint32_t)at/(PREFILL_K/8);
        const uint32_t col=k0+((uint32_t)at%(PREFILL_K/8))*8u;
        const bool valid=active[r]&&col<logical_k;
        const uint32_t input_row=input_per_route?route[r]:route[r]/top_k;
        const __nv_bfloat16 *source=valid?
            x+(uint64_t)input_row*input_stride+col:x;
        const uint32_t remaining=valid?logical_k-col:0u;
        const int bytes=(int)(remaining>=8u?16u:remaining*2u);
        async_copy_16(destination+lie_spark_decode::activation_at<true>((int)r,(int)(col-k0)),source,bytes);
    }
}

__device__ __forceinline__ void queue_route_x_tile(
    const __nv_bfloat16 *x,__nv_bfloat16 *destination,const uint32_t *route,
    const uint32_t *active,uint32_t logical_k,uint32_t input_stride,
    uint32_t top_k,uint32_t input_per_route,uint32_t k0,int tid) {
    queue_route_x_tile_uncommitted(x,destination,route,active,logical_k,
        input_stride,top_k,input_per_route,k0,tid);
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ uint32_t load_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) | ((uint32_t)p[3] << 24u);
}

__device__ __forceinline__ lie_qwen4exp_quant::value iq2_xxs_quant_parts(
    const uint8_t *scale_bytes,const uint8_t *payload,uint32_t local) {
    const uint32_t group = local >> 5u;
    const uint32_t in_group = local & 31u;
    const uint32_t sub = in_group >> 3u;
    const uint32_t lane = in_group & 7u;
    const uint8_t *qs = payload + group * 8u;
    const uint8_t code = qs[sub];
    const uint32_t aux = load_u32(qs + 4u);
    const uint32_t sign7 = (aux >> (7u * sub)) & 127u;
    const uint32_t signs = sign7 ^ ((__popc(sign7) & 1u) << 7u);
    const uint32_t magnitude =
        (uint32_t)((__ldg(lie_qwen4exp_iq2xxs_grid+code) >> (8u * lane)) & 255u);
    const float d = __half2float(*reinterpret_cast<const __half *>(scale_bytes));
    const float scale = (float)((aux >> 27u) | 1u) * 0.125f;
    const float signed_magnitude = (signs & (1u << lane)) ? -(float)magnitude : (float)magnitude;
    return {signed_magnitude,d*scale,0.f};
}

__device__ __forceinline__ float iq2_xxs_value_parts(
    const uint8_t *scale,const uint8_t *payload,uint32_t local) {
    return iq2_xxs_quant_parts(scale,payload,local).weight();
}

__device__ __forceinline__ float iq2_xxs_value(const uint8_t *row,uint32_t k) {
    const uint32_t block_index=k>>8u;
    const uint8_t *block=row+(uint64_t)block_index*66u;
    return iq2_xxs_value_parts(block,block+2u,k&255u);
}

__device__ __forceinline__ lie_qwen4exp_quant::value q2_k_quant(const uint8_t *row, uint32_t k) {
    const uint32_t block_index = k >> 8u;
    const uint32_t local = k & 255u;
    const uint32_t chunk = local >> 7u;
    const uint32_t within = local & 127u;
    const uint32_t group = within >> 4u;
    const uint32_t shift = (group >> 1u) * 2u;
    const uint32_t side = group & 1u;
    const uint32_t q_index = chunk * 32u + side * 16u + (within & 15u);
    const uint8_t *block = row + (uint64_t)block_index * 84u;
    const uint8_t scale = block[group + chunk * 8u];
    const uint8_t q = (block[16u + q_index] >> shift) & 3u;
    const float d = __half2float(*reinterpret_cast<const __half *>(block + 80u));
    const float dmin = __half2float(*reinterpret_cast<const __half *>(block + 82u));
    return {(float)q,d*(float)(scale&15u),-dmin*(float)(scale>>4u)};
}

__device__ __forceinline__ float q2_k_value(const uint8_t *row,uint32_t k) {
    return q2_k_quant(row,k).weight();
}

__device__ __forceinline__ float expert_weight_value(const uint8_t *row,
                                                       uint32_t weight_type,
                                                       uint32_t k) {
    return weight_type == LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS
        ? iq2_xxs_value(row,k) : q2_k_value(row,k);
}



template<int WIDTH=PREFILL_N,int THREADS=PREFILL_THREADS>
__device__ __forceinline__ void queue_expert_block_tile_uncommitted(
    const uint8_t *weights,uint64_t row_bytes,uint32_t weight_type,
    uint32_t n0,uint32_t output_rows,uint32_t block_index,
    uint8_t *destination,uint32_t stage,int tid) {
    const uint32_t block_bytes=weight_type==LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS?66u:84u;
    const uint32_t chunks=block_bytes/4u;
    const uint64_t expert_bytes=(uint64_t)WIDTH*PREFILL_WEIGHT_STRIDE;
    const uint8_t *zero_source=reinterpret_cast<const uint8_t *>(
        ((uintptr_t)weights+3u)&~(uintptr_t)3u);
    uint8_t *weight_stage=destination+(uint64_t)stage*expert_bytes;
    for(int at=tid;at<WIDTH*(int)chunks;at+=THREADS) {
        const uint32_t row_offset=(uint32_t)at/chunks;
        const uint32_t chunk=(uint32_t)at%chunks;
        const uint32_t row=n0+row_offset;
        const bool valid=row<output_rows;
        const uint8_t *source=valid?
            weights+(uint64_t)row*row_bytes+(uint64_t)block_index*block_bytes:weights;
        uint8_t *target=weight_stage+(size_t)row_offset*PREFILL_WEIGHT_STRIDE;
        if(weight_type==LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS) {
            if(valid&&(((uintptr_t)source&3u)==2u)) {
                async_copy_4(target+4u+chunk*4u,source+2u+chunk*4u,4);
                if(chunk==0u) {
                    target[0]=source[0];target[1]=source[1];
                    target[68]=4u;
                }
            } else {
                async_copy_4(target+chunk*4u,valid?source+chunk*4u:zero_source,
                    valid?4:0);
                if(valid&&chunk==0u) {
                    target[64]=source[64];target[65]=source[65];
                    target[68]=2u;
                }
            }
        } else {
            async_copy_4(target+chunk*4u,valid?source+chunk*4u:zero_source,
                valid?4:0);
        }
    }
}

/* SP02's 32-row tile is a direct IQ2 adaptation of the Spark Geo fragment.
 * One 16-byte cp.async copies adjacent lanes' two 8-byte source groups. */
template<int BN,int THREADS>
__device__ __forceinline__ void queue_packed_iq2_pair_block_uncommitted(
    const uint8_t *expert,uint32_t blocks_k,uint32_t block_index,
    uint32_t out_first,uint32_t output_rows,uint8_t *destination,
    uint32_t stage,int tid,uint32_t source_tile_bytes) {
    constexpr uint32_t tile_bytes=4224u,copy_bytes=(BN/32u)*tile_bytes;
    uint8_t *target=destination+(size_t)stage*copy_bytes;
    for(uint32_t at=(uint32_t)tid;at<copy_bytes/16u;at+=THREADS) {
        const uint32_t row_tile=at/(tile_bytes/16u);
        const uint32_t offset=(at%(tile_bytes/16u))*16u;
        const uint32_t first=out_first+row_tile*32u;
        const bool valid=first<output_rows;
        const uint8_t *source=valid?
            expert+((uint64_t)(first/32u)*blocks_k+block_index)*source_tile_bytes+offset:expert;
        async_copy_16(target+at*16u,source,valid?16:0);
    }
}

template<int BN,int THREADS>
__device__ __forceinline__ void queue_packed_q2_down_block_uncommitted(
    const uint8_t *expert,uint32_t blocks_k,uint32_t block_index,
    uint32_t out_first,uint32_t output_rows,uint8_t *destination,
    uint32_t stage,int tid) {
    constexpr uint32_t tile_bytes=2688u,copy_bytes=(BN/32u)*tile_bytes;
    uint8_t *target=destination+(size_t)stage*copy_bytes;
    for(uint32_t at=(uint32_t)tid;at<copy_bytes/16u;at+=THREADS) {
        const uint32_t row_tile=at/(tile_bytes/16u);
        const uint32_t offset=(at%(tile_bytes/16u))*16u;
        const uint32_t first=out_first+row_tile*32u;
        const bool valid=first<output_rows;
        const uint8_t *source=valid?
            expert+((uint64_t)(first/32u)*blocks_k+block_index)*tile_bytes+offset:expert;
        async_copy_16(target+at*16u,source,valid?16:0);
    }
}

template<int NT>
__device__ __forceinline__ lie_spark_decode::source_fragment<1,NT> decode_packed_q2_down(
    const uint8_t *stage,uint32_t out_first,uint32_t output_rows,
    uint32_t local_k,int wn,int lane) {
    lie_spark_decode::source_fragment<1,NT> result={};
    #pragma unroll
    for(int j=0;j<NT;++j) {
        const uint32_t row=(uint32_t)(wn*(NT*8)+j*8+(lane>>2));
        if(out_first+row>=output_rows)continue;
        const uint8_t *tile=stage+(size_t)(row/32u)*2688u;
        const uint32_t r=row&31u,group=local_k/16u;
        const uint8_t *plane=tile+128u+group*160u;
        const uint32_t codes=*reinterpret_cast<const uint32_t *>(plane+32u+r*4u);
        const uint32_t scale=plane[r];
        const uint32_t halves=*reinterpret_cast<const uint32_t *>(tile+r*4u);
        const float d=__half2float(__ushort_as_half((uint16_t)halves))*(float)(scale&15u);
        const float bias=-__half2float(__ushort_as_half((uint16_t)(halves>>16u)))*(float)(scale>>4u);
        #pragma unroll
        for(int v=0;v<4;++v) {
            const unsigned k=(unsigned)(lane&3)*2u+(v&1u)+(v>>1u)*8u;
            const float q=(float)((codes>>(k*2u))&3u);
            const float weight=__fmaf_rn(q,d,bias);
            result.b[j][0][v>>1u]|=(uint32_t)__bfloat16_as_ushort(
                __float2bfloat16_rn(weight))<<((v&1u)*16u);
        }
    }
    return result;
}

template<int NT>
__device__ __forceinline__ void decode_packed_iq2_pair(
    lie_spark_decode::source_fragment<1,NT> (&fragments)[2],
    const uint8_t *stage,uint32_t out_first,uint32_t output_rows,
    uint32_t local_k,int wn,int lane) {
    const uint32_t group=local_k/32u;
    const uint32_t within=local_k%32u+(uint32_t)(lane&3)*2u;
    const uint32_t sub=within/8u;
    const uint32_t byte=within%8u;
    #pragma unroll
    for(int j=0;j<NT;++j) {
        const uint32_t row=(uint32_t)(wn*(NT*8)+j*8+(lane>>2));
        if(out_first+row>=output_rows)continue;
        const uint32_t tile=row/32u,local_row=row%32u;
        const uint8_t *base=stage+(size_t)tile*4224u;
        #pragma unroll
        for(uint32_t matrix=0;matrix<2u;++matrix) {
            const uint8_t *payload=base+128u+((group*2u+matrix)*32u+local_row)*8u;
            const uint32_t codes=load_u32(payload),aux=load_u32(payload+4u);
            const uint32_t c0=(codes>>(sub*8u))&255u;
            const uint32_t c1=(codes>>((sub+1u)*8u))&255u;
            const uint64_t v0=__ldg(lie_qwen4exp_iq2xxs_grid+c0);
            const uint64_t v1=__ldg(lie_qwen4exp_iq2xxs_grid+c1);
            const uint32_t sign0=(aux>>(7u*sub))&127u;
            const uint32_t sign1=(aux>>(7u*(sub+1u)))&127u;
            const uint32_t signs0=sign0^((__popc(sign0)&1u)<<7u);
            const uint32_t signs1=sign1^((__popc(sign1)&1u)<<7u);
            const uint16_t half=(uint16_t)base[(matrix*32u+local_row)*2u]|
                (uint16_t)((uint16_t)base[(matrix*32u+local_row)*2u+1u]<<8u);
            const float d=__half2float(__ushort_as_half(half));
            const float scale=d*((float)((aux>>27u)|1u)*0.125f);
            const uint64_t grids[2]={v0,v1};
            const uint32_t signs[2]={signs0,signs1};
            #pragma unroll
            for(int h=0;h<2;++h) {
                uint32_t word=0u;
                #pragma unroll
                for(int v=0;v<2;++v) {
                    const uint32_t lane_byte=byte+(uint32_t)v;
                    const float mag=(float)((grids[h]>>(lane_byte*8u))&255u);
                    const float signed_mag=(signs[h]&(1u<<lane_byte))?-mag:mag;
                    const float weight=__fmaf_rn(signed_mag,scale,0.f);
                    word|=(uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(weight))<<(v*16);
                }
                fragments[matrix].b[j][0][h]=word;
            }
        }
    }
}


#include "qwen4exp_shared_q8_prefill.cuh"

/* Grouped16/64-route prefill decodes each lane's original expert bytes into MMA
 * BF16 operand registers, with XOR-swizzled activations. Raw 256-element blocks
 * retain two async stages and four K64 uses; no shared dequantized planes. */
template<bool PIPELINED,int BM=PREFILL_M,int BN=PREFILL_N,bool SHARED=false,
         bool PACKED=false,int X_STAGES=PREFILL_STAGES,
         int W_STAGES=PREFILL_WEIGHT_STAGES>
__global__ void qwen4exp_q2_expert_mm_grouped_register_prefill(
    const __nv_bfloat16 *__restrict__ x,const uint8_t *__restrict__ weights,
    const int32_t *__restrict__ items,const int32_t *__restrict__ members,
    const int32_t *__restrict__ counts,void *__restrict__ output,
    uint32_t output_rows,uint32_t physical_k,uint32_t logical_k,
    uint32_t input_stride,uint32_t top_k,uint32_t experts,
    uint32_t weight_type,uint32_t shared_expert_id,uint32_t input_per_route,
    uint32_t output_bf16,uint32_t route_tile,uint32_t groups_per_item,
    uint32_t *status,const uint8_t *packed_weights=nullptr,
    const uint8_t *shared_w0=nullptr,
    const uint8_t *shared_w1=nullptr) {
    constexpr int WM=BM==64&&BN==128?2:1,WN=4,THREADS=WM*WN*32;
    constexpr int MT=BM/WM/16,NT=BN/WN/8;
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,wm=warp/WN,wn=warp%WN;
    if(__ldg(counts+2)) {
        if(tid==0)atomicOr(status,1u);
        return;
    }
    const uint32_t item=blockIdx.y/groups_per_item;
    if(item>=(uint32_t)__ldg(counts))return;
    const uint32_t group_offset=(blockIdx.y%groups_per_item)*BM;
    const int32_t expert_id=__ldg(items+3u*item);
    const uint32_t first=(uint32_t)__ldg(items+3u*item+1u);
    const uint32_t count=(uint32_t)__ldg(items+3u*item+2u);
    const uint32_t out_first=blockIdx.x*BN;
    __shared__ uint32_t route[BM],active[BM];
    for(uint32_t r=(uint32_t)tid;r<BM;r+=THREADS) {
        const uint32_t offset=group_offset+r;
        active[r]=offset<count&&offset<route_tile;
        route[r]=0u;
        if(active[r])route[r]=(uint32_t)__ldg(members+first+offset);
    }
    __syncthreads();
    const uint32_t available=count>group_offset?count-group_offset:0u;
    const uint32_t active_rows=available<route_tile-group_offset?available:route_tile-group_offset;
    if(shared_expert_id&&expert_id==(int32_t)shared_expert_id) {
        if constexpr(SHARED) {
            extern __shared__ __align__(32) unsigned char shared_q8_bytes[];
            shared_q8_prefill<PIPELINED,BM,BN,false>(x,shared_w0,shared_w1,output,
                route,active,active_rows,logical_k,input_stride,top_k,input_per_route,
                output_rows,out_first,output_bf16,0.f,shared_q8_bytes);
            return;
        }
        else {
            for(int at=tid;at<BM*BN;at+=THREADS) {
                const uint32_t r=(uint32_t)at/BN;
                const uint32_t col=out_first+(uint32_t)at%BN;
                if(active[r]&&col<output_rows) {
                    const size_t index=(size_t)route[r]*output_rows+col;
                    if(output_bf16)static_cast<__nv_bfloat16*>(output)[index]=__float2bfloat16_rn(0.f);
                    else static_cast<float*>(output)[index]=0.f;
                }
            }
            return;
        }
    }
    if(expert_id<0||(uint32_t)expert_id>=experts) {
        if(tid==0)atomicOr(status,1u);
        return;
    }

    const uint64_t row_bytes=(uint64_t)(physical_k/256u)*
        (weight_type==LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS?66u:84u);
    const uint8_t *expert_weights=PACKED?nullptr:weights+(uint64_t)(uint32_t)expert_id*output_rows*row_bytes;
    const uint8_t *expert_packed=PACKED?
        packed_weights+(uint64_t)(uint32_t)expert_id*(output_rows/32u)*
            (physical_k/256u)*2688u:nullptr;
    extern __shared__ __align__(32) unsigned char shared_bytes[];
    __nv_bfloat16 *sx=reinterpret_cast<__nv_bfloat16*>(shared_bytes);
    constexpr int x_stages=PIPELINED?X_STAGES:1;
    uint8_t *compressed=reinterpret_cast<uint8_t*>(sx+x_stages*BM*PREFILL_K);
    lie_spark_decode::tile16<true,NT> acc[MT];
    for(int mi=0;mi<MT;++mi)acc[mi].clear();

    const uint32_t k_tiles=((PACKED?logical_k:physical_k)+PREFILL_K-1u)/PREFILL_K;
    const uint32_t weight_blocks=physical_k/256u;
    int next_tile=0,queued=0;
    if constexpr(PIPELINED) {
        /* Source Pre stages STAGES-1 groups before the first MMA. Keep one
         * activation tile per async group; packed K256 operands have their
         * own ring because four K64 tiles reuse each source block. */
        for(int s=0;s<X_STAGES-1&&s<(int)k_tiles;++s) {
            queue_route_x_tile_uncommitted<BM,THREADS>(x,
                sx+(size_t)s*BM*PREFILL_K,route,active,logical_k,
                input_stride,top_k,input_per_route,(uint32_t)s*PREFILL_K,tid);
            if(s==0) {
                if constexpr(PACKED)
                    queue_packed_q2_down_block_uncommitted<BN,THREADS>(expert_packed,
                        weight_blocks,0u,out_first,output_rows,compressed,0u,tid);
                else queue_expert_block_tile_uncommitted<BN,THREADS>(expert_weights,row_bytes,weight_type,
                    out_first,output_rows,0u,compressed,0u,tid);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            ++next_tile;++queued;
        }
    }
    for(uint32_t tile_index=0;tile_index<k_tiles;++tile_index) {
        const uint32_t k0=tile_index*PREFILL_K;
        const uint32_t stage=PIPELINED?(tile_index%X_STAGES):0u;
        __nv_bfloat16 *x_tile=sx+(size_t)stage*BM*PREFILL_K;
        if constexpr(PIPELINED) {
            wait_route_x_groups(queued);
            __syncthreads();
        } else {
            for(int at=tid;at<BM*PREFILL_K;at+=THREADS) {
                const uint32_t r=(uint32_t)at/PREFILL_K;
                const uint32_t col=k0+(uint32_t)at%PREFILL_K;
                if(active[r]&&col<logical_k) {
                    const uint32_t input_row=input_per_route?route[r]:route[r]/top_k;
                    x_tile[lie_spark_decode::activation_at<true>((int)r,at%PREFILL_K)]=x[(uint64_t)input_row*input_stride+col];
                } else x_tile[lie_spark_decode::activation_at<true>((int)r,at%PREFILL_K)]=__float2bfloat16_rn(0.f);
            }
        }
        const uint32_t weight_stage=(tile_index/4u)%W_STAGES;
        if constexpr(PIPELINED) {
            if(next_tile<(int)k_tiles) {
                queue_route_x_tile_uncommitted<BM,THREADS>(x,
                    sx+(size_t)(next_tile%X_STAGES)*BM*PREFILL_K,
                    route,active,logical_k,input_stride,top_k,input_per_route,
                    (uint32_t)next_tile*PREFILL_K,tid);
                const uint32_t next_weight=tile_index==1u?2u:tile_index/4u+
                    (W_STAGES>2&&tile_index>=4u?2u:1u);
                const bool weight_prefetch=(tile_index%4u==0u||
                    (W_STAGES>2&&tile_index==1u))&&next_weight<weight_blocks;
                if(weight_prefetch) {
                    const uint32_t block=next_weight;
                    if constexpr(PACKED)
                        queue_packed_q2_down_block_uncommitted<BN,THREADS>(expert_packed,
                            weight_blocks,block,out_first,output_rows,
                            compressed,block%W_STAGES,tid);
                    else queue_expert_block_tile_uncommitted<BN,THREADS>(expert_weights,row_bytes,
                            weight_type,out_first,output_rows,block,
                            compressed,block%W_STAGES,tid);
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
                ++next_tile;
                ++queued;
            }
        }
        __syncthreads();
        for(int kb=0;kb<PREFILL_K;kb+=16) {
            auto source=[&](int nr,int kc) {
                const uint32_t row=(uint32_t)(wn*(BN/WN)+nr),col=k0+(uint32_t)kc;
                if(out_first+row>=output_rows||col>=(PACKED?logical_k:physical_k))return 0.f;
                if constexpr(PIPELINED) {
                    const uint8_t *block=compressed+
                        ((size_t)weight_stage*BN+row)*PREFILL_WEIGHT_STRIDE;
                    const uint32_t local=k0%256u+(uint32_t)kc;
                    if(weight_type==LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS)
                        return iq2_xxs_value_parts(block,block+block[68],local);
                    return q2_k_value(block,local);
                } else return expert_weight_value(expert_weights+
                    (uint64_t)(out_first+row)*row_bytes,weight_type,col);
            };
            lie_spark_decode::source_fragment<1,NT> fragment={};
            if constexpr(PACKED)
                fragment=decode_packed_q2_down<NT>(compressed+
                    (size_t)weight_stage*(BN/32u)*2688u,
                    out_first,output_rows,k0%256u+(uint32_t)kb,wn,lane);
            else fragment=lie_spark_decode::tile16<true,NT>::template decode_source<1>(source,kb);
            #pragma unroll
            for(int mi=0;mi<MT;++mi)if((uint32_t)(wm*(BM/WM)+mi*16)<active_rows) {
                uint32_t a[4];lie_spark_decode::tile16<true,NT>::load_activation_swizzled(a,x_tile+(wm*(BM/WM)+mi*16)*PREFILL_K,kb);
                acc[mi].multiply_fragment(a,fragment);
            }
        }
        __syncthreads();
        if constexpr(PIPELINED)--queued;
    }
    for(int mi=0;mi<MT;++mi)if((uint32_t)(wm*(BM/WM)+mi*16)<active_rows)
        #pragma unroll
        for(int j=0;j<NT;++j)
            #pragma unroll
            for(int h=0;h<2;++h) {
                const uint32_t r=(uint32_t)(wm*(BM/WM)+mi*16+(lane>>2)+h*8);
                const uint32_t col=out_first+(uint32_t)(wn*(BN/WN)+j*8+(lane&3)*2);
                #pragma unroll
                for(int v=0;v<2;++v)if(active[r]&&col+(uint32_t)v<output_rows) {
                    const size_t index=(size_t)route[r]*output_rows+col+v;
                    const float value=acc[mi].acc[j][2*h+v];
                    if(output_bf16)static_cast<__nv_bfloat16*>(output)[index]=__float2bfloat16_rn(value);
                    else static_cast<float*>(output)[index]=value;
                }
            }
}

/* Fused grouped IQ2_XXS gate/up prefill.16/64 routes reuse weight fragments
 * across one/four M16 tiles, skipping wholly inactive row tiles. Each original 256-element gate/up source block is
 * prefetched into two shared stages and reused across four K64 slices. */
template<bool PIPELINED,int BM=PREFILL_M,int BN=PREFILL_N,bool SHARED=false,bool PACKED=false,
         int X_STAGES=PREFILL_STAGES,int W_STAGES=PREFILL_WEIGHT_STAGES>
__global__ void qwen4exp_iq2_gate_up_grouped_register_prefill(
    const __nv_bfloat16 *__restrict__ x,const uint8_t *__restrict__ gate_weights,
    const uint8_t *__restrict__ up_weights,const uint8_t *__restrict__ packed_weights,
    const int32_t *__restrict__ items,
    const int32_t *__restrict__ members,const int32_t *__restrict__ counts,
    __nv_bfloat16 *__restrict__ output,uint32_t output_rows,uint32_t physical_k,
    uint32_t input_stride,uint32_t top_k,uint32_t experts,uint32_t shared_expert_id,
    float swiglu_limit,uint32_t route_tile,uint32_t groups_per_item,uint32_t *status,const uint8_t *shared_w0=nullptr,
    const uint8_t *shared_w1=nullptr,uint32_t iq2_tile_bytes=4224u) {
    constexpr int WM=BM==64&&BN==128?2:1,WN=4,THREADS=WM*WN*32;
    constexpr int MT=BM/WM/16,NT=BN/WN/8;
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,wm=warp/WN,wn=warp%WN;
    if(__ldg(counts+2)) {
        if(tid==0)atomicOr(status,1u);
        return;
    }
    const uint32_t item=blockIdx.y/groups_per_item;
    if(item>=(uint32_t)__ldg(counts))return;
    const uint32_t group_offset=(blockIdx.y%groups_per_item)*BM;
    const int32_t expert_id=__ldg(items+3u*item);
    const uint32_t first=(uint32_t)__ldg(items+3u*item+1u);
    const uint32_t count=(uint32_t)__ldg(items+3u*item+2u);
    const uint32_t out_first=blockIdx.x*BN;
    __shared__ uint32_t route[BM],active[BM];
    for(uint32_t r=(uint32_t)tid;r<BM;r+=THREADS) {
        const uint32_t offset=group_offset+r;
        active[r]=offset<count&&offset<route_tile;
        route[r]=0u;
        if(active[r])route[r]=(uint32_t)__ldg(members+first+offset);
    }
    __syncthreads();
    const uint32_t available=count>group_offset?count-group_offset:0u;
    const uint32_t active_rows=available<route_tile-group_offset?available:route_tile-group_offset;
    if(shared_expert_id&&expert_id==(int32_t)shared_expert_id) {
        if constexpr(SHARED) {
            extern __shared__ __align__(32) unsigned char shared_q8_bytes[];
            shared_q8_prefill<PIPELINED,BM,BN,true>(x,shared_w0,shared_w1,output,
                route,active,active_rows,physical_k,input_stride,top_k,0u,
                output_rows,out_first,1u,swiglu_limit,shared_q8_bytes);
            return;
        }
        else {
            for(int at=tid;at<BM*BN;at+=THREADS) {
                const uint32_t r=(uint32_t)at/BN;
                const uint32_t col=out_first+(uint32_t)at%BN;
                if(active[r]&&col<output_rows)
                    output[(uint64_t)route[r]*output_rows+col]=__float2bfloat16_rn(0.f);
            }
            return;
        }
    }
    if(expert_id<0||(uint32_t)expert_id>=experts) {
        if(tid==0)atomicOr(status,1u);
        return;
    }

    const uint64_t row_bytes=(uint64_t)(physical_k/256u)*66u;
    const uint8_t *expert_gate=PACKED?nullptr:gate_weights+(uint64_t)(uint32_t)expert_id*output_rows*row_bytes;
    const uint8_t *expert_up=PACKED?nullptr:up_weights+(uint64_t)(uint32_t)expert_id*output_rows*row_bytes;
    const uint8_t *expert_packed=packed_weights?
        packed_weights+(uint64_t)(uint32_t)expert_id*(output_rows/32u)*(physical_k/256u)*iq2_tile_bytes:nullptr;
    extern __shared__ __align__(32) unsigned char shared_bytes[];
    __nv_bfloat16 *sx=reinterpret_cast<__nv_bfloat16*>(shared_bytes);
    constexpr int x_stages=PIPELINED?X_STAGES:1;
    uint8_t *compressed_gate=reinterpret_cast<uint8_t*>(sx+x_stages*BM*PREFILL_K);
    uint8_t *compressed_up=compressed_gate;
    if constexpr(PIPELINED&&!PACKED)
        compressed_up+=W_STAGES*BN*PREFILL_WEIGHT_STRIDE;
    lie_spark_decode::tile16<true,NT> gate_acc[MT],up_acc[MT];
    for(int mi=0;mi<MT;++mi) {gate_acc[mi].clear();up_acc[mi].clear();}

    const uint32_t k_tiles=(physical_k+PREFILL_K-1u)/PREFILL_K;
    const uint32_t weight_blocks=physical_k/256u;
    int next_tile=0,queued=0;
    if constexpr(PIPELINED) {
        for(int s=0;s<X_STAGES-1&&s<(int)k_tiles;++s) {
            queue_route_x_tile_uncommitted<BM,THREADS>(x,
                sx+(size_t)s*BM*PREFILL_K,route,active,physical_k,
                input_stride,top_k,0u,(uint32_t)s*PREFILL_K,tid);
            if(s==0) {
                if constexpr(PACKED)
                    queue_packed_iq2_pair_block_uncommitted<BN,THREADS>(expert_packed,
                        weight_blocks,0u,out_first,output_rows,compressed_gate,0u,tid,iq2_tile_bytes);
                else {
                    queue_expert_block_tile_uncommitted<BN,THREADS>(expert_gate,row_bytes,
                        LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS,out_first,output_rows,0u,
                        compressed_gate,0u,tid);
                    queue_expert_block_tile_uncommitted<BN,THREADS>(expert_up,row_bytes,
                        LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS,out_first,output_rows,0u,
                        compressed_up,0u,tid);
                }
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            ++next_tile;++queued;
        }
    }
    for(uint32_t tile_index=0;tile_index<k_tiles;++tile_index) {
        const uint32_t k0=tile_index*PREFILL_K;
        const uint32_t stage=PIPELINED?(tile_index%X_STAGES):0u;
        __nv_bfloat16 *x_tile=sx+(size_t)stage*BM*PREFILL_K;
        if constexpr(PIPELINED) {
            wait_route_x_groups(queued);
            __syncthreads();
        } else {
            for(int at=tid;at<BM*PREFILL_K;at+=THREADS) {
                const uint32_t r=(uint32_t)at/PREFILL_K;
                const uint32_t col=k0+(uint32_t)at%PREFILL_K;
                if(active[r]&&col<physical_k) {
                    const uint32_t token=route[r]/top_k;
                    x_tile[lie_spark_decode::activation_at<true>((int)r,at%PREFILL_K)]=x[(uint64_t)token*input_stride+col];
                } else x_tile[lie_spark_decode::activation_at<true>((int)r,at%PREFILL_K)]=__float2bfloat16_rn(0.f);
            }
        }
        if constexpr(PIPELINED) {
            if(next_tile<(int)k_tiles) {
                queue_route_x_tile_uncommitted<BM,THREADS>(x,
                    sx+(size_t)(next_tile%X_STAGES)*BM*PREFILL_K,
                    route,active,physical_k,input_stride,top_k,0u,
                    (uint32_t)next_tile*PREFILL_K,tid);
                const uint32_t next_weight=tile_index==1u?2u:tile_index/4u+
                    (W_STAGES>2&&tile_index>=4u?2u:1u);
                const bool weight_prefetch=(tile_index%4u==0u||
                    (W_STAGES>2&&tile_index==1u))&&next_weight<weight_blocks;
                if(weight_prefetch) {
                    const uint32_t weight_stage=next_weight%W_STAGES;
                    if constexpr(PACKED)
                        queue_packed_iq2_pair_block_uncommitted<BN,THREADS>(expert_packed,
                            weight_blocks,next_weight,out_first,output_rows,
                            compressed_gate,weight_stage,tid,iq2_tile_bytes);
                    else {
                        queue_expert_block_tile_uncommitted<BN,THREADS>(expert_gate,row_bytes,
                            LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS,out_first,output_rows,
                            next_weight,compressed_gate,weight_stage,tid);
                        queue_expert_block_tile_uncommitted<BN,THREADS>(expert_up,row_bytes,
                            LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS,out_first,output_rows,
                            next_weight,compressed_up,weight_stage,tid);
                    }
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
                ++next_tile;
                ++queued;
            }
        }
        const uint32_t weight_stage=(tile_index/4u)%W_STAGES;
        __syncthreads();
        for(int kb=0;kb<PREFILL_K;kb+=16) {
            if constexpr(PACKED) {
                lie_spark_decode::source_fragment<1,NT> fragments[2]={};
                decode_packed_iq2_pair<NT>(fragments,
                    compressed_gate+(size_t)weight_stage*(BN/32u)*4224u,
                    out_first,output_rows,k0%256u+(uint32_t)kb,wn,lane);
                #pragma unroll
                for(int mi=0;mi<MT;++mi)if((uint32_t)(wm*(BM/WM)+mi*16)<active_rows) {
                    uint32_t a[4];lie_spark_decode::tile16<true,NT>::load_activation_swizzled(
                        a,x_tile+(wm*(BM/WM)+mi*16)*PREFILL_K,kb);
                    gate_acc[mi].multiply_fragment(a,fragments[0]);
                    up_acc[mi].multiply_fragment(a,fragments[1]);
                }
            } else for(uint32_t matrix=0;matrix<2u;++matrix) {
                auto source=[&](int nr,int kc) {
                    const uint32_t row=(uint32_t)(wn*(BN/WN)+nr),col=k0+(uint32_t)kc;
                    if(out_first+row>=output_rows||col>=physical_k)return 0.f;
                    if constexpr(PIPELINED) {
                        const uint8_t *compressed=matrix?compressed_up:compressed_gate;
                        const uint8_t *block=compressed+
                            ((size_t)weight_stage*BN+row)*PREFILL_WEIGHT_STRIDE;
                        return iq2_xxs_value_parts(block,block+block[68],k0%256u+(uint32_t)kc);
                    } else return expert_weight_value((matrix?expert_up:expert_gate)+
                        (uint64_t)(out_first+row)*row_bytes,LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS,col);
                };
                const auto fragment=lie_spark_decode::tile16<true,NT>::template decode_source<1>(source,kb);
                #pragma unroll
                for(int mi=0;mi<MT;++mi)if((uint32_t)(wm*(BM/WM)+mi*16)<active_rows) {
                    uint32_t a[4];lie_spark_decode::tile16<true,NT>::load_activation_swizzled(a,x_tile+(wm*(BM/WM)+mi*16)*PREFILL_K,kb);
                    if(matrix)up_acc[mi].multiply_fragment(a,fragment);
                    else gate_acc[mi].multiply_fragment(a,fragment);
                }
            }
        }
        __syncthreads();
        if constexpr(PIPELINED)--queued;
    }
    for(int mi=0;mi<MT;++mi)if((uint32_t)(wm*(BM/WM)+mi*16)<active_rows)
        #pragma unroll
        for(int j=0;j<NT;++j)
            #pragma unroll
            for(int h=0;h<2;++h) {
                const uint32_t r=(uint32_t)(wm*(BM/WM)+mi*16+(lane>>2)+h*8);
                const uint32_t col=out_first+(uint32_t)(wn*(BN/WN)+j*8+(lane&3)*2);
                #pragma unroll
                for(int v=0;v<2;++v)if(active[r]&&col+(uint32_t)v<output_rows) {
                    const size_t index=(size_t)route[r]*output_rows+col+v;
                    const float activated=swiglu(gate_acc[mi].acc[j][2*h+v],
                        up_acc[mi].acc[j][2*h+v],swiglu_limit);
                    output[index]=__float2bfloat16_rn(activated);
                }
            }
}

static lie_status cuda_result(cudaError_t result, lie_error *e) {
    if (result == cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message, sizeof(e->message),
                         "Qwen4Exp Q2 expert enqueue failed: %s", cudaGetErrorString(result));
    return LIE_BACKEND_FAILED;
}
}

extern "C" lie_status lie_cuda_qwen4exp_experts_prepare_shared(
    lie_kernel_setup *setup,lie_cuda_qwen4exp_expert_launch *out,lie_error *e) {
    if(!out)return LIE_INVALID;
    lie_cuda_qwen4exp_expert_launch p={};
    p.abi_version=LIE_CUDA_QWEN4EXP_EXPERT_LAUNCH_ABI;p.struct_bytes=sizeof(p);
    int device=-1;lie_status st=cuda_result(cudaGetDevice(&device),e);
    if(st!=LIE_OK)return st;
    p.device=device;
    const void *symbols[]={
        reinterpret_cast<const void *>(lie_qwen4exp_decode::kernel<true,false,true>),
        reinterpret_cast<const void *>(lie_qwen4exp_decode::kernel<false,false,true>),
        reinterpret_cast<const void *>(lie_qwen4exp_decode::kernel<true,true,true>),
        reinterpret_cast<const void *>(lie_qwen4exp_decode::kernel<false,false,true,true>),
        reinterpret_cast<const void *>(lie_qwen4exp_decode::kernel<true,true,true,true>),
        reinterpret_cast<const void *>(lie_qwen4exp_decode::kernel<false,false,true,false,true>),
        reinterpret_cast<const void *>(lie_qwen4exp_decode::kernel<true,true,true,false,true>),
        reinterpret_cast<const void *>(lie_qwen4exp_decode::kernel<false,false,true,true,true>),
        reinterpret_cast<const void *>(lie_qwen4exp_decode::kernel<true,true,true,true,true>)};
    uint32_t *caps[]={&p.iq2_blocks,&p.q2_blocks,&p.gate_up_blocks,
        &p.shared_q2_blocks,&p.shared_gate_up_blocks,
        &p.packed_q2_blocks,&p.packed_gate_up_blocks,
        &p.packed_shared_q2_blocks,&p.packed_shared_gate_up_blocks};
    for(unsigned i=0;i<9u;++i) {
        uint64_t capacity=0;
        st=lie_cuda_kernel_setup_capacity(setup,symbols[i],128u,0u,&capacity,e);
        if(st!=LIE_OK)return st;
        *caps[i]=(uint32_t)capacity;
    }
    *out=p;return LIE_OK;
}

static lie_status decode_device(const lie_cuda_qwen4exp_expert_launch &p,lie_error *e) {
    int current=-1;lie_status st=cuda_result(cudaGetDevice(&current),e);
    if(st!=LIE_OK)return st;
    if(current==p.device)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"Qwen4Exp expert launch belongs to another CUDA device");
    return LIE_WRONG_OWNER;
}

static lie_status expert_enqueue_impl(
    const lie_cuda_qwen4exp_expert_args *a, lie_error *e, bool clear_status,
    bool source_decode=true) {
    lie_cuda_qwen4exp_expert_sizes sizes;
    lie_status st = lie_cuda_qwen4exp_expert_validate(a, &sizes, e);
    if (st != LIE_OK) return st;
    if(a->grouped_decode) {
        st=decode_device(a->decode_launch,e);if(st!=LIE_OK)return st;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(a->stream);
    if (clear_status) {
        st = cuda_result(cudaMemsetAsync(a->status.data, 0, sizeof(uint32_t), stream), e);
        if (st != LIE_OK) return st;
    }
    if(source_decode&&a->rows<=8u&&!a->grouped_prefill) {
        auto launch=[&](auto iq2,auto packed_mode,auto shared_mode) {
            constexpr bool IQ2=decltype(iq2)::value,PACKED=decltype(packed_mode)::value;
            constexpr bool SHARED=decltype(shared_mode)::value;
            lie_ds4_spark::moe_mv<IQ2,false,PACKED,SHARED><<<
                dim3((a->output_rows+3u)/4u,a->top_k,a->rows),128,0,stream>>>(
                a->output.data,(const __nv_bfloat16 *)a->x.data,
                (const int32_t *)a->expert_ids.data,(const uint8_t *)a->weights.data,
                nullptr,(const uint8_t *)a->packed_weights.data,
                (const uint8_t *)a->shared_weights.data,nullptr,
                a->experts,a->top_k,a->logical_k,a->output_rows,a->physical_k,
                a->input_stride,a->shared_expert_id,a->input_per_route,a->output_bf16,
                0.f,(uint32_t *)a->status.data,
                a->grouped_decode?(const int32_t *)a->route_plan.counts.data:nullptr);
        };
        if(a->weight_type==LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS)
            launch(std::true_type{},std::false_type{},std::false_type{});
        else if(a->packed_weights.data) {
            if(a->shared_weights.data)launch(std::false_type{},std::true_type{},std::true_type{});
            else launch(std::false_type{},std::true_type{},std::false_type{});
        } else if(a->shared_weights.data)launch(std::false_type{},std::false_type{},std::true_type{});
        else launch(std::false_type{},std::false_type{},std::false_type{});
        return cuda_result(cudaGetLastError(),e);
    }
    if (a->grouped_prefill) {
        const uint32_t route_tile = sizes.route_plan.tile;
        const auto policy=lie_spark_expert_prefill_launch(route_tile,a->output_rows,
            !!a->packed_weights.data,0u,!!a->shared_weights.data);
        const uint32_t bm=policy.bm,bn=policy.bn;
        const uint32_t groups_per_item =
            (route_tile + bm - 1u) / bm;
        const bool input_aligned=(a->input_stride%8u)==0u&&
            ((uintptr_t)a->x.data%16u)==0u;
        const bool weights_aligned=a->weight_type==LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS?
            ((uintptr_t)a->weights.data%2u)==0u:
            ((uintptr_t)a->weights.data%4u)==0u;
        bool aligned=input_aligned&&weights_aligned;
        bool packed=aligned&&a->packed_weights.data;
        const bool deeper=policy.x_stages==4u&&packed;
        if(aligned&&bm==64u&&bn==128u) {
            static thread_local bool ready[2][2]={};
            bool &configured=ready[!!a->shared_weights.data][packed];
            if(!configured) {
                const size_t requested=policy.shared_bytes;
                const void *symbol=packed?
                    (a->shared_weights.data?
                        reinterpret_cast<const void *>(deeper?
                            qwen4exp_q2_expert_mm_grouped_register_prefill<true,64,128,true,true,4,3>:
                            qwen4exp_q2_expert_mm_grouped_register_prefill<true,64,128,true,true>):
                        reinterpret_cast<const void *>(deeper?
                            qwen4exp_q2_expert_mm_grouped_register_prefill<true,64,128,false,true,4,3>:
                            qwen4exp_q2_expert_mm_grouped_register_prefill<true,64,128,false,true>)):
                    (a->shared_weights.data?
                        reinterpret_cast<const void *>(qwen4exp_q2_expert_mm_grouped_register_prefill<true,64,128,true,false>):
                        reinterpret_cast<const void *>(qwen4exp_q2_expert_mm_grouped_register_prefill<true,64,128,false,false>));
                const cudaError_t code=cudaFuncSetAttribute(symbol,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,(int)requested);
                if(code==cudaSuccess)configured=true;
                else {(void)cudaGetLastError();aligned=false;packed=false;}
            }
        }
        const size_t shared_bytes=aligned?policy.shared_bytes:
            (size_t)bm*PREFILL_K*sizeof(__nv_bfloat16);
        if(!packed&&!a->weights.data) {
            if(e)std::snprintf(e->message,sizeof(e->message),"Packed-only down requires aligned packed CUDA staging");
            return LIE_UNSUPPORTED;
        }
        auto launch=[&](auto block_rows,auto block_columns,auto shared_mode) {
            constexpr bool SHARED=decltype(shared_mode)::value;
            constexpr int BM=decltype(block_rows)::value,BN=decltype(block_columns)::value;
            constexpr int THREADS=(BM==64&&BN==128?8:4)*32;
            if(packed&&aligned&&deeper)qwen4exp_q2_expert_mm_grouped_register_prefill<true,BM,BN,SHARED,true,4,3><<<
                dim3(sizes.grid_output, sizes.grid_groups),THREADS,shared_bytes,stream>>>(
                static_cast<const __nv_bfloat16 *>(a->x.data),
                static_cast<const uint8_t *>(a->weights.data),
                static_cast<const int32_t *>(a->route_plan.items.data),
                static_cast<const int32_t *>(a->route_plan.members.data),
                static_cast<const int32_t *>(a->route_plan.counts.data), a->output.data,
                a->output_rows, a->physical_k, a->logical_k, a->input_stride,
                a->top_k, a->experts, a->weight_type, a->shared_expert_id,
                a->input_per_route, a->output_bf16, route_tile, groups_per_item,
                static_cast<uint32_t *>(a->status.data),
                static_cast<const uint8_t *>(a->packed_weights.data),
                static_cast<const uint8_t *>(a->shared_weights.data));
            else if(packed&&aligned)qwen4exp_q2_expert_mm_grouped_register_prefill<true,BM,BN,SHARED,true><<<
                dim3(sizes.grid_output, sizes.grid_groups),THREADS,shared_bytes,stream>>>(
                static_cast<const __nv_bfloat16 *>(a->x.data),
                static_cast<const uint8_t *>(a->weights.data),
                static_cast<const int32_t *>(a->route_plan.items.data),
                static_cast<const int32_t *>(a->route_plan.members.data),
                static_cast<const int32_t *>(a->route_plan.counts.data), a->output.data,
                a->output_rows, a->physical_k, a->logical_k, a->input_stride,
                a->top_k, a->experts, a->weight_type, a->shared_expert_id,
                a->input_per_route, a->output_bf16, route_tile, groups_per_item,
                static_cast<uint32_t *>(a->status.data),
                static_cast<const uint8_t *>(a->packed_weights.data),
                static_cast<const uint8_t *>(a->shared_weights.data));
            else if(aligned)qwen4exp_q2_expert_mm_grouped_register_prefill<true,BM,BN,SHARED><<<
                dim3(sizes.grid_output, sizes.grid_groups),THREADS,shared_bytes,stream>>>(
                static_cast<const __nv_bfloat16 *>(a->x.data),
                static_cast<const uint8_t *>(a->weights.data),
                static_cast<const int32_t *>(a->route_plan.items.data),
                static_cast<const int32_t *>(a->route_plan.members.data),
                static_cast<const int32_t *>(a->route_plan.counts.data), a->output.data,
                a->output_rows, a->physical_k, a->logical_k, a->input_stride,
                a->top_k, a->experts, a->weight_type, a->shared_expert_id,
                a->input_per_route, a->output_bf16, route_tile, groups_per_item,
                static_cast<uint32_t *>(a->status.data),
                nullptr,
                static_cast<const uint8_t *>(a->shared_weights.data));
            else qwen4exp_q2_expert_mm_grouped_register_prefill<false,BM,BN,SHARED><<<
                dim3(sizes.grid_output, sizes.grid_groups),THREADS,shared_bytes,stream>>>(
                static_cast<const __nv_bfloat16 *>(a->x.data),
                static_cast<const uint8_t *>(a->weights.data),
                static_cast<const int32_t *>(a->route_plan.items.data),
                static_cast<const int32_t *>(a->route_plan.members.data),
                static_cast<const int32_t *>(a->route_plan.counts.data), a->output.data,
                a->output_rows, a->physical_k, a->logical_k, a->input_stride,
                a->top_k, a->experts, a->weight_type, a->shared_expert_id,
                a->input_per_route, a->output_bf16, route_tile, groups_per_item,
                static_cast<uint32_t *>(a->status.data),
                nullptr,
                static_cast<const uint8_t *>(a->shared_weights.data));
        };
        auto shape=[&](auto shared_mode) {
            if(bm==64u) {
                if(bn==128u)launch(std::integral_constant<int,64>{},std::integral_constant<int,128>{},shared_mode);
                else launch(std::integral_constant<int,64>{},std::integral_constant<int,64>{},shared_mode);
            } else launch(std::integral_constant<int,16>{},std::integral_constant<int,64>{},shared_mode);
        };
        if(a->shared_weights.data)shape(std::true_type{});else shape(std::false_type{});
    } else {
        const uint64_t units=(uint64_t)(a->grouped_decode?sizes.grid_groups:sizes.grid_rows)*sizes.grid_output;
        const uint64_t needed=(units+lie_qwen4exp_decode::WARPS-1u)/lie_qwen4exp_decode::WARPS;
        auto launch=[&](auto iq2,auto grouped,auto shared_mode,auto packed_mode) {
            constexpr bool IQ2=decltype(iq2)::value,GROUPED=decltype(grouped)::value;
            constexpr bool SHARED=decltype(shared_mode)::value,PACKED=decltype(packed_mode)::value;
            const uint32_t capacity=GROUPED?(PACKED?
                (SHARED?a->decode_launch.packed_shared_q2_blocks:a->decode_launch.packed_q2_blocks):
                (SHARED?a->decode_launch.shared_q2_blocks:
                 IQ2?a->decode_launch.iq2_blocks:a->decode_launch.q2_blocks)):65535u;
            const uint32_t blocks=(uint32_t)(needed>capacity?capacity:needed);
            lie_qwen4exp_decode::kernel<IQ2,false,GROUPED,SHARED,PACKED><<<blocks,128,0,stream>>>(
                static_cast<const __nv_bfloat16 *>(a->x.data),
                static_cast<const uint8_t *>(a->weights.data),nullptr,
                static_cast<const int32_t *>(a->expert_ids.data),
                static_cast<const int32_t *>(a->route_plan.items.data),
                static_cast<const int32_t *>(a->route_plan.members.data),
                static_cast<const int32_t *>(a->route_plan.counts.data),a->output.data,
                a->output_rows,a->physical_k,a->logical_k,a->input_stride,
                a->top_k,a->experts,a->shared_expert_id,a->input_per_route,
                a->output_bf16,0.f,static_cast<uint32_t *>(a->status.data),units,
                static_cast<const uint8_t *>(a->shared_weights.data),nullptr,
                static_cast<const uint8_t *>(a->packed_weights.data));
        };
        auto format=[&](auto grouped) {
            if(a->weight_type==LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS)
                launch(std::true_type{},grouped,std::false_type{},std::false_type{});
            else if(a->shared_weights.data) {
                if(a->packed_weights.data)launch(std::false_type{},grouped,std::true_type{},std::true_type{});
                else launch(std::false_type{},grouped,std::true_type{},std::false_type{});
            } else if(a->packed_weights.data)
                launch(std::false_type{},grouped,std::false_type{},std::true_type{});
            else launch(std::false_type{},grouped,std::false_type{},std::false_type{});
        };
        if(a->grouped_decode)format(std::true_type{});else format(std::false_type{});
    }
    return cuda_result(cudaGetLastError(), e);
}

extern "C" lie_status lie_cuda_qwen4exp_expert_enqueue(
    const lie_cuda_qwen4exp_expert_args *a, lie_error *e) {
    return expert_enqueue_impl(a, e, true);
}

extern "C" lie_status lie_cuda_qwen4exp_expert_enqueue_sticky(
    const lie_cuda_qwen4exp_expert_args *a, lie_error *e) {
    return expert_enqueue_impl(a, e, false);
}

static lie_status gate_up_enqueue_impl(
    const lie_cuda_qwen4exp_gate_up_args *a, lie_error *e,bool source_decode) {
    lie_cuda_qwen4exp_gate_up_sizes sizes;
    lie_status st = lie_cuda_qwen4exp_gate_up_validate(a, &sizes, e);
    if (st != LIE_OK) return st;
    if(a->grouped_decode) {
        st=decode_device(a->decode_launch,e);if(st!=LIE_OK)return st;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(a->stream);
    st = cuda_result(cudaMemsetAsync(a->status.data, 0, sizeof(uint32_t), stream), e);
    if (st != LIE_OK) return st;
    if(source_decode&&a->rows<=8u&&!a->grouped_prefill) {
        auto launch=[&](auto packed_mode,auto shared_mode) {
            constexpr bool PACKED=decltype(packed_mode)::value,SHARED=decltype(shared_mode)::value;
            auto format=[&](auto expanded_mode) {
            constexpr bool EXPANDED=PACKED&&decltype(expanded_mode)::value;
            lie_ds4_spark::moe_mv<true,true,PACKED,SHARED,EXPANDED><<<
                dim3((a->output_rows+3u)/4u,a->top_k,a->rows),128,0,stream>>>(
                a->output.data,(const __nv_bfloat16 *)a->x.data,
                (const int32_t *)a->expert_ids.data,(const uint8_t *)a->gate_weights.data,
                (const uint8_t *)a->up_weights.data,(const uint8_t *)a->packed_gate_up.data,
                (const uint8_t *)a->shared_gate_weights.data,(const uint8_t *)a->shared_up_weights.data,
                a->experts,a->top_k,a->physical_k,a->output_rows,a->physical_k,
                a->input_stride,a->shared_expert_id,0u,1u,a->swiglu_limit,
                (uint32_t *)a->status.data,
                a->grouped_decode?(const int32_t *)a->route_plan.counts.data:nullptr);
            };
            if(a->packed_gate_up_kind==LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED)format(std::true_type{});
            else format(std::false_type{});
        };
        if(a->packed_gate_up.data) {
            if(a->shared_gate_weights.data)launch(std::true_type{},std::true_type{});
            else launch(std::true_type{},std::false_type{});
        } else if(a->shared_gate_weights.data)launch(std::false_type{},std::true_type{});
        else launch(std::false_type{},std::false_type{});
        return cuda_result(cudaGetLastError(),e);
    }
    if (a->grouped_prefill) {
        const uint32_t route_tile = sizes.route_plan.tile;
        const auto policy=lie_spark_expert_prefill_launch(route_tile,a->output_rows,
            !!a->packed_gate_up.data,1u,!!a->shared_gate_weights.data);
        const uint32_t bm=policy.bm,bn=policy.bn;
        const uint32_t groups_per_item =
            (route_tile + bm - 1u) / bm;
        bool aligned=(a->input_stride%8u)==0u&&
            ((uintptr_t)a->x.data%16u)==0u&&
            ((uintptr_t)a->gate_weights.data%2u)==0u&&
            ((uintptr_t)a->up_weights.data%2u)==0u;
        const bool packed=aligned&&a->packed_gate_up.data;
        const bool deeper=policy.x_stages==4u&&packed;
        if(aligned) {
            static thread_local bool ready[2][2][2][2]={};
            bool &configured=ready[!!a->shared_gate_weights.data][bm==64u][bn==128u][packed];
            if(!configured) {
                const size_t requested=policy.shared_bytes;
                auto symbol=[&](auto shared_mode) -> const void * {
                    constexpr bool SHARED=decltype(shared_mode)::value;
                    if(packed) {
                        if(deeper) {
                            if(bn==128u)return reinterpret_cast<const void *>(qwen4exp_iq2_gate_up_grouped_register_prefill<true,64,128,SHARED,true,4,3>);
                            if(bm==64u)return reinterpret_cast<const void *>(qwen4exp_iq2_gate_up_grouped_register_prefill<true,64,64,SHARED,true,4,3>);
                            return reinterpret_cast<const void *>(qwen4exp_iq2_gate_up_grouped_register_prefill<true,16,64,SHARED,true,4,3>);
                        }
                        if(bn==128u)return reinterpret_cast<const void *>(qwen4exp_iq2_gate_up_grouped_register_prefill<true,64,128,SHARED,true>);
                        if(bm==64u)return reinterpret_cast<const void *>(qwen4exp_iq2_gate_up_grouped_register_prefill<true,64,64,SHARED,true>);
                        return reinterpret_cast<const void *>(qwen4exp_iq2_gate_up_grouped_register_prefill<true,16,64,SHARED,true>);
                    }
                    if(bn==128u)return reinterpret_cast<const void *>(qwen4exp_iq2_gate_up_grouped_register_prefill<true,64,128,SHARED>);
                    if(bm==64u)return reinterpret_cast<const void *>(qwen4exp_iq2_gate_up_grouped_register_prefill<true,64,64,SHARED>);
                    return reinterpret_cast<const void *>(qwen4exp_iq2_gate_up_grouped_register_prefill<true,16,64,SHARED>);
                };
                const cudaError_t code=cudaFuncSetAttribute(a->shared_gate_weights.data?
                    symbol(std::true_type{}):symbol(std::false_type{}),
                    cudaFuncAttributeMaxDynamicSharedMemorySize,(int)requested);
                if(code==cudaSuccess)configured=true;
                else {(void)cudaGetLastError();aligned=false;}
            }
        }
        const size_t shared_bytes=aligned?policy.shared_bytes:
            (size_t)bm*PREFILL_K*sizeof(__nv_bfloat16);
        if((!aligned||!packed)&&(!a->gate_weights.data||!a->up_weights.data)) {
            if(e)std::snprintf(e->message,sizeof(e->message),"Packed-only gate/up requires aligned packed CUDA staging");
            return LIE_UNSUPPORTED;
        }
        auto launch=[&](auto block_rows,auto block_columns,auto shared_mode) {
            constexpr bool SHARED=decltype(shared_mode)::value;
            constexpr int BM=decltype(block_rows)::value,BN=decltype(block_columns)::value;
            constexpr int THREADS=(BM==64&&BN==128?8:4)*32;
            if(packed&&aligned&&deeper)qwen4exp_iq2_gate_up_grouped_register_prefill<true,BM,BN,SHARED,true,4,3><<<
                dim3(sizes.grid_output, sizes.grid_groups),THREADS,shared_bytes,stream>>>(
                static_cast<const __nv_bfloat16 *>(a->x.data),
                static_cast<const uint8_t *>(a->gate_weights.data),
                static_cast<const uint8_t *>(a->up_weights.data),
                static_cast<const uint8_t *>(a->packed_gate_up.data),
                static_cast<const int32_t *>(a->route_plan.items.data),
                static_cast<const int32_t *>(a->route_plan.members.data),
                static_cast<const int32_t *>(a->route_plan.counts.data),
                static_cast<__nv_bfloat16 *>(a->output.data), a->output_rows,
                a->physical_k, a->input_stride, a->top_k, a->experts,
                a->shared_expert_id, a->swiglu_limit, route_tile, groups_per_item,
                static_cast<uint32_t *>(a->status.data),
                static_cast<const uint8_t *>(a->shared_gate_weights.data),
                static_cast<const uint8_t *>(a->shared_up_weights.data),
                lie_expert_iq2_pair_tile_bytes(a->packed_gate_up_kind));
            else if(packed&&aligned)qwen4exp_iq2_gate_up_grouped_register_prefill<true,BM,BN,SHARED,true><<<
                dim3(sizes.grid_output, sizes.grid_groups),THREADS,shared_bytes,stream>>>(
                static_cast<const __nv_bfloat16 *>(a->x.data),
                static_cast<const uint8_t *>(a->gate_weights.data),
                static_cast<const uint8_t *>(a->up_weights.data),
                static_cast<const uint8_t *>(a->packed_gate_up.data),
                static_cast<const int32_t *>(a->route_plan.items.data),
                static_cast<const int32_t *>(a->route_plan.members.data),
                static_cast<const int32_t *>(a->route_plan.counts.data),
                static_cast<__nv_bfloat16 *>(a->output.data), a->output_rows,
                a->physical_k, a->input_stride, a->top_k, a->experts,
                a->shared_expert_id, a->swiglu_limit, route_tile, groups_per_item,
                static_cast<uint32_t *>(a->status.data),
                static_cast<const uint8_t *>(a->shared_gate_weights.data),
                static_cast<const uint8_t *>(a->shared_up_weights.data),
                lie_expert_iq2_pair_tile_bytes(a->packed_gate_up_kind));
            else if(aligned)qwen4exp_iq2_gate_up_grouped_register_prefill<true,BM,BN,SHARED><<<
                dim3(sizes.grid_output, sizes.grid_groups),THREADS,shared_bytes,stream>>>(
                static_cast<const __nv_bfloat16 *>(a->x.data),
                static_cast<const uint8_t *>(a->gate_weights.data),
                static_cast<const uint8_t *>(a->up_weights.data),
                nullptr,
                static_cast<const int32_t *>(a->route_plan.items.data),
                static_cast<const int32_t *>(a->route_plan.members.data),
                static_cast<const int32_t *>(a->route_plan.counts.data),
                static_cast<__nv_bfloat16 *>(a->output.data), a->output_rows,
                a->physical_k, a->input_stride, a->top_k, a->experts,
                a->shared_expert_id, a->swiglu_limit, route_tile, groups_per_item,
                static_cast<uint32_t *>(a->status.data),
                static_cast<const uint8_t *>(a->shared_gate_weights.data),
                static_cast<const uint8_t *>(a->shared_up_weights.data),
                lie_expert_iq2_pair_tile_bytes(a->packed_gate_up_kind));
            else qwen4exp_iq2_gate_up_grouped_register_prefill<false,BM,BN,SHARED><<<
                dim3(sizes.grid_output, sizes.grid_groups),THREADS,shared_bytes,stream>>>(
                static_cast<const __nv_bfloat16 *>(a->x.data),
                static_cast<const uint8_t *>(a->gate_weights.data),
                static_cast<const uint8_t *>(a->up_weights.data),
                nullptr,
                static_cast<const int32_t *>(a->route_plan.items.data),
                static_cast<const int32_t *>(a->route_plan.members.data),
                static_cast<const int32_t *>(a->route_plan.counts.data),
                static_cast<__nv_bfloat16 *>(a->output.data), a->output_rows,
                a->physical_k, a->input_stride, a->top_k, a->experts,
                a->shared_expert_id, a->swiglu_limit, route_tile, groups_per_item,
                static_cast<uint32_t *>(a->status.data),
                static_cast<const uint8_t *>(a->shared_gate_weights.data),
                static_cast<const uint8_t *>(a->shared_up_weights.data),
                lie_expert_iq2_pair_tile_bytes(a->packed_gate_up_kind));
        };
        auto shape=[&](auto shared_mode) {
            if(bm==64u) {
                if(bn==128u)launch(std::integral_constant<int,64>{},std::integral_constant<int,128>{},shared_mode);
                else launch(std::integral_constant<int,64>{},std::integral_constant<int,64>{},shared_mode);
            } else launch(std::integral_constant<int,16>{},std::integral_constant<int,64>{},shared_mode);
        };
        if(a->shared_gate_weights.data)shape(std::true_type{});else shape(std::false_type{});
    } else {
        const uint64_t units=(uint64_t)(a->grouped_decode?sizes.grid_groups:sizes.grid_rows)*sizes.grid_output;
        const uint64_t needed=(units+lie_qwen4exp_decode::WARPS-1u)/lie_qwen4exp_decode::WARPS;
        auto launch=[&](auto grouped,auto shared_mode,auto packed_mode) {
        constexpr bool GROUPED=decltype(grouped)::value,SHARED=decltype(shared_mode)::value;
        constexpr bool PACKED=decltype(packed_mode)::value;
        const uint32_t capacity=GROUPED?(PACKED?
            (SHARED?a->decode_launch.packed_shared_gate_up_blocks:a->decode_launch.packed_gate_up_blocks):
            (SHARED?a->decode_launch.shared_gate_up_blocks:a->decode_launch.gate_up_blocks)):65535u;
        const uint32_t blocks=(uint32_t)(needed>capacity?capacity:needed);
        lie_qwen4exp_decode::kernel<true,true,GROUPED,SHARED,PACKED><<<blocks,128,0,stream>>>(
            static_cast<const __nv_bfloat16 *>(a->x.data),
            static_cast<const uint8_t *>(a->gate_weights.data),
            static_cast<const uint8_t *>(a->up_weights.data),
            static_cast<const int32_t *>(a->expert_ids.data),
                static_cast<const int32_t *>(a->route_plan.items.data),
                static_cast<const int32_t *>(a->route_plan.members.data),
                static_cast<const int32_t *>(a->route_plan.counts.data),a->output.data,
            a->output_rows,a->physical_k,a->physical_k,a->input_stride,
            a->top_k,a->experts,a->shared_expert_id,0u,1u,a->swiglu_limit,
            static_cast<uint32_t *>(a->status.data),units,
            static_cast<const uint8_t *>(a->shared_gate_weights.data),
            static_cast<const uint8_t *>(a->shared_up_weights.data),
            static_cast<const uint8_t *>(a->packed_gate_up.data),
            lie_expert_iq2_pair_tile_bytes(a->packed_gate_up_kind));
        };
        auto grouped=[&](auto shared_mode) {
            if(a->grouped_decode) {
                if(a->packed_gate_up.data)launch(std::true_type{},shared_mode,std::true_type{});
                else launch(std::true_type{},shared_mode,std::false_type{});
            } else if(a->packed_gate_up.data)
                launch(std::false_type{},shared_mode,std::true_type{});
            else launch(std::false_type{},shared_mode,std::false_type{});
        };
        if(a->shared_gate_weights.data)grouped(std::true_type{});else grouped(std::false_type{});
    }
    return cuda_result(cudaGetLastError(), e);
}

extern "C" lie_status lie_cuda_qwen4exp_gate_up_enqueue(
    const lie_cuda_qwen4exp_gate_up_args *a,lie_error *e) {
    return gate_up_enqueue_impl(a,e,true);
}
#ifdef LIE_CUDA_NUMERIC_TESTS
extern "C" lie_status lie_test_qwen4exp_spark_expert_enqueue(
    const lie_cuda_qwen4exp_expert_args *a,lie_error *e) {
    return expert_enqueue_impl(a,e,true,false);
}
extern "C" lie_status lie_test_qwen4exp_spark_gate_up_enqueue(
    const lie_cuda_qwen4exp_gate_up_args *a,lie_error *e) {
    return gate_up_enqueue_impl(a,e,false);
}
#endif
