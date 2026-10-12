// SPDX-License-Identifier: MIT AND Apache-2.0
// Direct CUDA execution of original Antirez IQ2_XXS/Q2_K expert bytes.
// The IQ2_XXS codebook is the hash-verified upstream table in this directory;
// no weights are decoded, repacked or converted during loading.
#include "lie/cuda_qwen4exp_q2_experts.h"
#include "experts.cuh"
#include "spark_decode_tile.cuh"
#include "cuda_spark_prefill_policy.h"
#include "qwen4exp_iq2xxs_grid.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <type_traits>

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

__device__ __forceinline__ float iq2_xxs_value_parts(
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
    return (d * scale) * signed_magnitude;
}

__device__ __forceinline__ float iq2_xxs_value(const uint8_t *row,uint32_t k) {
    const uint32_t block_index=k>>8u;
    const uint8_t *block=row+(uint64_t)block_index*66u;
    return iq2_xxs_value_parts(block,block+2u,k&255u);
}

__device__ __forceinline__ float q2_k_value(const uint8_t *row, uint32_t k) {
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
    return d * (float)(scale & 15u) * (float)q - dmin * (float)(scale >> 4u);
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


__global__ void qwen4exp_q2_expert_mm(
    const __nv_bfloat16 *__restrict__ x, const uint8_t *__restrict__ weights,
    const int32_t *__restrict__ expert_ids, void *__restrict__ output,
    uint32_t rows, uint32_t output_rows, uint32_t physical_k,
    uint32_t logical_k, uint32_t input_stride, uint32_t experts,
    uint32_t top_k, uint32_t weight_type, uint32_t shared_expert_id,
    uint32_t input_per_route, uint32_t output_bf16,
    uint32_t *status) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t routed_row = blockIdx.y;
    const uint32_t out_first = blockIdx.x * LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA;
    const uint32_t token = routed_row / top_k;
    const int32_t expert_id = expert_ids[routed_row];
    if (shared_expert_id && expert_id == (int32_t)shared_expert_id) {
        if (threadIdx.x == 0) {
            for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
                const uint32_t out_row = out_first + t;
                if (out_row >= output_rows) break;
                const uint64_t at = (uint64_t)routed_row * output_rows + out_row;
                if (output_bf16) static_cast<__nv_bfloat16 *>(output)[at] = __float2bfloat16_rn(0.0f);
                else static_cast<float *>(output)[at] = 0.0f;
            }
        }
        return;
    }
    if (expert_id < 0 || (uint32_t)expert_id >= experts) {
        if (threadIdx.x == 0) {
            atomicOr(status, 1u);
            for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
                const uint32_t out_row = out_first + t;
                if (out_row >= output_rows) break;
                const uint64_t at = (uint64_t)routed_row * output_rows + out_row;
                if (output_bf16) static_cast<__nv_bfloat16 *>(output)[at] = __float2bfloat16_rn(0.0f);
                else static_cast<float *>(output)[at] = 0.0f;
            }
        }
        return;
    }
    const uint64_t row_bytes =
        (uint64_t)(physical_k / 256u) * (weight_type == LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS ? 66u : 84u);
    const uint8_t *row_weights[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA];
    uint32_t valid[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA];
    for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
        const uint32_t out_row = out_first + t;
        valid[t] = out_row < output_rows;
        row_weights[t] = valid[t] ? weights +
            ((uint64_t)(uint32_t)expert_id * output_rows + out_row) * row_bytes : weights;
    }
    const uint32_t input_row = input_per_route ? routed_row : token;
    const __nv_bfloat16 *row_x = x + (uint64_t)input_row * input_stride;
    float sums[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA] = {0.f, 0.f, 0.f, 0.f};
    for (uint32_t k = threadIdx.x; k < physical_k; k += blockDim.x) {
        const float xv = k < logical_k ? __bfloat162float(row_x[k]) : 0.0f;
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
            if (!valid[t]) continue;
            const float wv = weight_type == LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS
                ? iq2_xxs_value(row_weights[t], k) : q2_k_value(row_weights[t], k);
            sums[t] = fmaf(xv, wv, sums[t]);
        }
    }
    for (int offset = 16; offset; offset >>= 1)
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t)
            sums[t] += __shfl_down_sync(0xffffffffu, sums[t], offset);
    __shared__ float warp_sum[4][LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA];
    if (lane == 0)
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t)
            warp_sum[warp][t] = sums[t];
    __syncthreads();
    if (warp == 0) {
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
            float total = lane < 4 ? warp_sum[lane][t] : 0.0f;
            for (int offset = 2; offset; offset >>= 1)
                total += __shfl_down_sync(0xffffffffu, total, offset);
            if (lane == 0 && valid[t]) {
                const uint32_t out_row = out_first + t;
                const uint64_t at = (uint64_t)routed_row * output_rows + out_row;
                if (output_bf16) static_cast<__nv_bfloat16 *>(output)[at] = __float2bfloat16_rn(total);
                else static_cast<float *>(output)[at] = total;
            }
        }
    }
    (void)rows;
}

__device__ __forceinline__ void queue_single_route_x_tile_uncommitted(
    const __nv_bfloat16 *x,__nv_bfloat16 *destination,uint32_t input_row,
    uint32_t logical_k,uint32_t input_stride,uint32_t k0,uint32_t stage,int tid) {
    __nv_bfloat16 *tile=destination+(size_t)stage*PREFILL_M*PREFILL_K;
    for(int at=tid;at<PREFILL_M*PREFILL_K/8;at+=PREFILL_THREADS) {
        const uint32_t row=(uint32_t)at/(PREFILL_K/8);
        const uint32_t col=k0+((uint32_t)at%(PREFILL_K/8))*8u;
        const bool valid=row==0u&&col<logical_k;
        const __nv_bfloat16 *source=valid?
            x+(uint64_t)input_row*input_stride+col:x;
        const uint32_t remaining=valid?logical_k-col:0u;
        const int bytes=(int)(remaining>=8u?16u:remaining*2u);
        async_copy_16(tile+lie_spark_decode::activation_at<true>((int)row,(int)(col-k0)),source,bytes);
    }
}

/* Single-route Tensor Core path keeps decode and small-batch expert work on
 * the same 16x64 Spark tile as grouped prefill. One real activation row is
 * padded to 16 rows; the output rows are reused across all four warps. The
 * original compressed 256-value blocks are staged twice and reused for their
 * four K64 products, while the activation tile uses three async stages. */
template<bool PIPELINED>
__global__ void qwen4exp_q2_expert_mm_register_decode(
    const __nv_bfloat16 *__restrict__ x,const uint8_t *__restrict__ weights,
    const int32_t *__restrict__ expert_ids,void *__restrict__ output,
    uint32_t output_rows,uint32_t physical_k,uint32_t logical_k,
    uint32_t input_stride,uint32_t experts,uint32_t top_k,uint32_t weight_type,
    uint32_t shared_expert_id,uint32_t input_per_route,uint32_t output_bf16,
    uint32_t *status) {
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
    const uint32_t routed_row=blockIdx.y,out_first=blockIdx.x*PREFILL_N;
    const int32_t expert_id=__ldg(expert_ids+routed_row);
    if(shared_expert_id&&expert_id==(int32_t)shared_expert_id) {
        for(uint32_t col=out_first+(uint32_t)tid;col<out_first+PREFILL_N;col+=PREFILL_THREADS)
            if(col<output_rows) {
                const size_t at=(size_t)routed_row*output_rows+col;
                if(output_bf16)static_cast<__nv_bfloat16*>(output)[at]=__float2bfloat16_rn(0.f);
                else static_cast<float*>(output)[at]=0.f;
            }
        return;
    }
    if(expert_id<0||(uint32_t)expert_id>=experts) {
        if(tid==0)atomicOr(status,1u);
        for(uint32_t col=out_first+(uint32_t)tid;col<out_first+PREFILL_N;col+=PREFILL_THREADS)
            if(col<output_rows) {
                const size_t at=(size_t)routed_row*output_rows+col;
                if(output_bf16)static_cast<__nv_bfloat16*>(output)[at]=__float2bfloat16_rn(0.f);
                else static_cast<float*>(output)[at]=0.f;
            }
        return;
    }

    const uint32_t input_row=input_per_route?routed_row:routed_row/top_k;
    const uint64_t row_bytes=(uint64_t)(physical_k/256u)*
        (weight_type==LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS?66u:84u);
    const uint8_t *expert_weights=weights+
        (uint64_t)(uint32_t)expert_id*output_rows*row_bytes;
    constexpr int x_stages=PIPELINED?PREFILL_STAGES:1;
    extern __shared__ __align__(32) unsigned char shared_bytes[];
    __nv_bfloat16 *sx=reinterpret_cast<__nv_bfloat16*>(shared_bytes);
    const size_t x_bytes=(size_t)x_stages*PREFILL_M*PREFILL_K*sizeof(__nv_bfloat16);
    uint8_t *compressed=reinterpret_cast<uint8_t*>(shared_bytes+x_bytes);
    __shared__ __align__(32) float staged[PREFILL_WARPS*16*16];
    lie_spark_decode::tile16<true> acc;
    acc.clear();

    const uint32_t k_tiles=(physical_k+PREFILL_K-1u)/PREFILL_K;
    const uint32_t weight_blocks=physical_k/256u;
    int next_tile=0,queued=0;
    if constexpr(PIPELINED) {
        queue_single_route_x_tile_uncommitted(x,sx,input_row,logical_k,
            input_stride,0u,0u,tid);
        queue_expert_block_tile_uncommitted(expert_weights,row_bytes,weight_type,
            out_first,output_rows,0u,compressed,0u,tid);
        asm volatile("cp.async.commit_group;" ::: "memory");
        ++next_tile;++queued;
        if(next_tile<(int)k_tiles) {
            queue_single_route_x_tile_uncommitted(x,sx,input_row,logical_k,
                input_stride,(uint32_t)next_tile*PREFILL_K,
                (uint32_t)next_tile%PREFILL_STAGES,tid);
            asm volatile("cp.async.commit_group;" ::: "memory");
            ++next_tile;++queued;
        }
    }
    for(uint32_t tile_index=0;tile_index<k_tiles;++tile_index) {
        const uint32_t k0=tile_index*PREFILL_K;
        const uint32_t x_stage=PIPELINED?(tile_index%PREFILL_STAGES):0u;
        __nv_bfloat16 *x_tile=sx+(size_t)x_stage*PREFILL_M*PREFILL_K;
        if constexpr(PIPELINED) {
            wait_route_x_groups(queued);
            __syncthreads();
        } else {
            for(int at=tid;at<PREFILL_M*PREFILL_K;at+=PREFILL_THREADS) {
                const uint32_t row=(uint32_t)at/PREFILL_K;
                const uint32_t col=k0+(uint32_t)at%PREFILL_K;
                const bool valid=row==0u&&col<logical_k;
                x_tile[lie_spark_decode::activation_at<true>(at/PREFILL_K,at%PREFILL_K)]=
                    valid?x[(uint64_t)input_row*input_stride+col]:
                    __float2bfloat16_rn(0.f);
            }
        }
        if constexpr(PIPELINED) {
            if(next_tile<(int)k_tiles) {
                queue_single_route_x_tile_uncommitted(x,sx,input_row,
                    logical_k,input_stride,
                    (uint32_t)next_tile*PREFILL_K,
                    (uint32_t)next_tile%PREFILL_STAGES,tid);
                if(tile_index%4u==0u&&tile_index/4u+1u<weight_blocks)
                    queue_expert_block_tile_uncommitted(expert_weights,row_bytes,
                        weight_type,out_first,output_rows,tile_index/4u+1u,
                        compressed,(tile_index/4u+1u)%PREFILL_WEIGHT_STAGES,tid);
                asm volatile("cp.async.commit_group;" ::: "memory");
                ++next_tile;++queued;
            }
        }
        __syncthreads();
        for(int kb=0;kb<PREFILL_K;kb+=16) {
            uint32_t a[4];lie_spark_decode::tile16<true>::load_activation_swizzled(a,x_tile,kb);
            auto source=[&](int nr,int kc) {
                const uint32_t row=out_first+(uint32_t)(warp*16+nr),col=k0+(uint32_t)kc;
                if(row>=output_rows||col>=physical_k)return 0.f;
                if constexpr(PIPELINED) {
                    const uint8_t *block=compressed+
                        (size_t)((tile_index/4u)%PREFILL_WEIGHT_STAGES)*PREFILL_N*PREFILL_WEIGHT_STRIDE+
                        (size_t)(warp*16+nr)*PREFILL_WEIGHT_STRIDE;
                    const uint32_t local=col%256u;
                    return weight_type==LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS?
                        iq2_xxs_value_parts(block,block+block[68],local):q2_k_value(block,local);
                } else return expert_weight_value(expert_weights+(uint64_t)row*row_bytes,weight_type,col);
            };
            acc.template multiply_source<3>(a,source,kb);
        }
        __syncthreads();
        if constexpr(PIPELINED)--queued;
    }
    float *slot=staged+(size_t)warp*16*16;
    acc.store(slot);
    __syncwarp();
    for(int col=lane;col<16;col+=32) {
        const uint32_t out_row=out_first+(uint32_t)warp*16u+(uint32_t)col;
        if(out_row<output_rows) {
            const size_t at=(size_t)routed_row*output_rows+out_row;
            if(output_bf16)static_cast<__nv_bfloat16*>(output)[at]=
                __float2bfloat16_rn(slot[col]);
            else static_cast<float*>(output)[at]=slot[col];
        }
    }
    __syncwarp();
}

__global__ void qwen4exp_iq2_gate_up(
    const __nv_bfloat16 *__restrict__ x,
    const uint8_t *__restrict__ gate_weights,
    const uint8_t *__restrict__ up_weights,
    const int32_t *__restrict__ expert_ids,
    __nv_bfloat16 *__restrict__ output,
    uint32_t output_rows, uint32_t physical_k, uint32_t input_stride,
    uint32_t top_k, uint32_t experts, uint32_t shared_expert_id,
    float swiglu_limit, uint32_t *status) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t routed_row = blockIdx.y;
    const uint32_t out_first = blockIdx.x * LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA;
    const uint32_t token = routed_row / top_k;
    const int32_t expert_id = expert_ids[routed_row];
    if (expert_id == (int32_t)shared_expert_id) {
        if (threadIdx.x == 0)
            for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
                const uint32_t out_row = out_first + t;
                if (out_row >= output_rows) break;
                output[(uint64_t)routed_row * output_rows + out_row] = __float2bfloat16_rn(0.0f);
            }
        return;
    }
    if (expert_id < 0 || (uint32_t)expert_id >= experts) {
        if (threadIdx.x == 0) {
            atomicOr(status, 1u);
            for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
                const uint32_t out_row = out_first + t;
                if (out_row >= output_rows) break;
                output[(uint64_t)routed_row * output_rows + out_row] = __float2bfloat16_rn(0.0f);
            }
        }
        return;
    }
    const uint64_t row_bytes = (uint64_t)(physical_k / 256u) * 66u;
    const __nv_bfloat16 *row_x = x + (uint64_t)token * input_stride;
    const uint8_t *gate_row[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA];
    const uint8_t *up_row[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA];
    uint32_t valid[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA];
    float gate_sum[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA] = {0.f, 0.f, 0.f, 0.f};
    float up_sum[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA] = {0.f, 0.f, 0.f, 0.f};
    for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
        const uint32_t out_row = out_first + t;
        valid[t] = out_row < output_rows;
        const uint64_t weight_row = (uint64_t)(uint32_t)expert_id * output_rows + out_row;
        gate_row[t] = valid[t] ? gate_weights + weight_row * row_bytes : gate_weights;
        up_row[t] = valid[t] ? up_weights + weight_row * row_bytes : up_weights;
    }
    for (uint32_t k = threadIdx.x; k < physical_k; k += blockDim.x) {
        const float xv = __bfloat162float(row_x[k]);
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
            if (!valid[t]) continue;
            gate_sum[t] = fmaf(xv, iq2_xxs_value(gate_row[t], k), gate_sum[t]);
            up_sum[t] = fmaf(xv, iq2_xxs_value(up_row[t], k), up_sum[t]);
        }
    }
    for (int offset = 16; offset; offset >>= 1) {
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
            gate_sum[t] += __shfl_down_sync(0xffffffffu, gate_sum[t], offset);
            up_sum[t] += __shfl_down_sync(0xffffffffu, up_sum[t], offset);
        }
    }
    __shared__ float warp_gate[4][LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA];
    __shared__ float warp_up[4][LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA];
    if (lane == 0) {
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
            warp_gate[warp][t] = gate_sum[t];
            warp_up[warp][t] = up_sum[t];
        }
    }
    __syncthreads();
    if (warp == 0) {
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
            float gate_total = lane < 4 ? warp_gate[lane][t] : 0.0f;
            float up_total = lane < 4 ? warp_up[lane][t] : 0.0f;
            for (int offset = 2; offset; offset >>= 1) {
                gate_total += __shfl_down_sync(0xffffffffu, gate_total, offset);
                up_total += __shfl_down_sync(0xffffffffu, up_total, offset);
            }
            if (lane == 0 && valid[t]) {
                const uint32_t out_row = out_first + t;
                const float activated = swiglu(gate_total, up_total, swiglu_limit);
                output[(uint64_t)routed_row * output_rows + out_row] =
                    __float2bfloat16_rn(activated);
            }
        }
    }
}

/* Single-route gate/up keeps the decode path fused while applying the Spark
 * 16x64 Tensor Core tile. One live activation row is padded to 16; both
 * original IQ2_XXS matrices are staged in two compressed-block slots and
 * reused across their four K64 products. The SwiGLU epilogue remains fused. */
__global__ void qwen4exp_iq2_gate_up_register_decode(
    const __nv_bfloat16 *__restrict__ x,const uint8_t *__restrict__ gate_weights,
    const uint8_t *__restrict__ up_weights,const int32_t *__restrict__ expert_ids,
    __nv_bfloat16 *__restrict__ output,uint32_t output_rows,uint32_t physical_k,
    uint32_t input_stride,uint32_t top_k,uint32_t experts,
    uint32_t shared_expert_id,float swiglu_limit,uint32_t *status) {
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
    const uint32_t routed_row=blockIdx.y,out_first=blockIdx.x*PREFILL_N;
    const int32_t expert_id=__ldg(expert_ids+routed_row);
    if(expert_id==(int32_t)shared_expert_id) {
        for(uint32_t col=out_first+(uint32_t)tid;col<out_first+PREFILL_N;col+=PREFILL_THREADS)
            if(col<output_rows)output[(size_t)routed_row*output_rows+col]=
                __float2bfloat16_rn(0.f);
        return;
    }
    if(expert_id<0||(uint32_t)expert_id>=experts) {
        if(tid==0)atomicOr(status,1u);
        for(uint32_t col=out_first+(uint32_t)tid;col<out_first+PREFILL_N;col+=PREFILL_THREADS)
            if(col<output_rows)output[(size_t)routed_row*output_rows+col]=
                __float2bfloat16_rn(0.f);
        return;
    }
    const uint32_t input_row=routed_row/top_k;
    const uint64_t row_bytes=(uint64_t)(physical_k/256u)*66u;
    const uint8_t *expert_gate=gate_weights+
        (uint64_t)(uint32_t)expert_id*output_rows*row_bytes;
    const uint8_t *expert_up=up_weights+
        (uint64_t)(uint32_t)expert_id*output_rows*row_bytes;

    extern __shared__ __align__(32) unsigned char shared_bytes[];
    __nv_bfloat16 *sx=reinterpret_cast<__nv_bfloat16*>(shared_bytes);
    const size_t x_bytes=(size_t)PREFILL_STAGES*PREFILL_M*PREFILL_K*
        sizeof(__nv_bfloat16);
    const size_t compressed_bytes=(size_t)PREFILL_WEIGHT_STAGES*PREFILL_N*
        PREFILL_WEIGHT_STRIDE;
    uint8_t *compressed_gate=reinterpret_cast<uint8_t*>(shared_bytes+x_bytes);
    uint8_t *compressed_up=compressed_gate+compressed_bytes;
    __shared__ __align__(32) float staged_gate[PREFILL_WARPS*16*16];
    __shared__ __align__(32) float staged_up[PREFILL_WARPS*16*16];
    lie_spark_decode::tile16<true> gate_acc,up_acc;
    gate_acc.clear();
    up_acc.clear();

    const uint32_t k_tiles=physical_k/PREFILL_K;
    const uint32_t weight_blocks=physical_k/256u;
    int next_tile=0,queued=0;
    queue_single_route_x_tile_uncommitted(x,sx,input_row,physical_k,
        input_stride,0u,0u,tid);
    queue_expert_block_tile_uncommitted(expert_gate,row_bytes,
        LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS,out_first,output_rows,0u,
        compressed_gate,0u,tid);
    queue_expert_block_tile_uncommitted(expert_up,row_bytes,
        LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS,out_first,output_rows,0u,
        compressed_up,0u,tid);
    asm volatile("cp.async.commit_group;" ::: "memory");
    ++next_tile;++queued;
    if(next_tile<(int)k_tiles) {
        queue_single_route_x_tile_uncommitted(x,sx,input_row,physical_k,
            input_stride,(uint32_t)next_tile*PREFILL_K,
            (uint32_t)next_tile%PREFILL_STAGES,tid);
        asm volatile("cp.async.commit_group;" ::: "memory");
        ++next_tile;++queued;
    }
    for(uint32_t tile_index=0;tile_index<k_tiles;++tile_index) {
        const uint32_t k0=tile_index*PREFILL_K;
        const uint32_t x_stage=tile_index%PREFILL_STAGES;
        __nv_bfloat16 *x_tile=sx+(size_t)x_stage*PREFILL_M*PREFILL_K;
        wait_route_x_groups(queued);
        __syncthreads();
        const uint32_t weight_stage=(tile_index/4u)%PREFILL_WEIGHT_STAGES;
        const uint8_t *raw_gate=compressed_gate+
            (size_t)weight_stage*PREFILL_N*PREFILL_WEIGHT_STRIDE;
        const uint8_t *raw_up=compressed_up+
            (size_t)weight_stage*PREFILL_N*PREFILL_WEIGHT_STRIDE;
        if(next_tile<(int)k_tiles) {
            queue_single_route_x_tile_uncommitted(x,sx,input_row,physical_k,
                input_stride,(uint32_t)next_tile*PREFILL_K,
                (uint32_t)next_tile%PREFILL_STAGES,tid);
            if(tile_index%4u==0u&&tile_index/4u+1u<weight_blocks) {
                const uint32_t next_weight=(tile_index/4u+1u)%PREFILL_WEIGHT_STAGES;
                queue_expert_block_tile_uncommitted(expert_gate,row_bytes,
                    LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS,out_first,output_rows,
                    tile_index/4u+1u,compressed_gate,next_weight,tid);
                queue_expert_block_tile_uncommitted(expert_up,row_bytes,
                    LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS,out_first,output_rows,
                    tile_index/4u+1u,compressed_up,next_weight,tid);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            ++next_tile;++queued;
        }
        __syncthreads();
        for(int kb=0;kb<PREFILL_K;kb+=16) {
            uint32_t a[4];lie_spark_decode::tile16<true>::load_activation_swizzled(a,x_tile,kb);
            auto gate_source=[&](int nr,int kc) {
                if(out_first+(uint32_t)(warp*16+nr)>=output_rows)return 0.f;
                const uint8_t *block=raw_gate+(size_t)(warp*16+nr)*PREFILL_WEIGHT_STRIDE;
                return iq2_xxs_value_parts(block,block+block[68],k0%256u+(uint32_t)kc);
            };
            auto up_source=[&](int nr,int kc) {
                if(out_first+(uint32_t)(warp*16+nr)>=output_rows)return 0.f;
                const uint8_t *block=raw_up+(size_t)(warp*16+nr)*PREFILL_WEIGHT_STRIDE;
                return iq2_xxs_value_parts(block,block+block[68],k0%256u+(uint32_t)kc);
            };
            gate_acc.template multiply_source<3>(a,gate_source,kb);
            up_acc.template multiply_source<3>(a,up_source,kb);
        }
        // Raw gate/up and activation slots stay live through both consumers.
        __syncthreads();
        --queued;
    }
    float *gate_slot=staged_gate+(size_t)warp*16*16;
    float *up_slot=staged_up+(size_t)warp*16*16;
    gate_acc.store(gate_slot);
    up_acc.store(up_slot);
    __syncwarp();
    for(int col=lane;col<16;col+=32) {
        const uint32_t out_row=out_first+(uint32_t)warp*16u+(uint32_t)col;
        if(out_row<output_rows) {
            const float value=swiglu(gate_slot[col],up_slot[col],swiglu_limit);
            output[(size_t)routed_row*output_rows+out_row]=__float2bfloat16_rn(value);
        }
    }
    __syncwarp();
}

/* Prefill variant: one CTA reuses each decoded weight across four routes in
 * the same expert group. Every item is still scattered to its original route
 * index, preserving router/HC ordering. */
__global__ void qwen4exp_q2_expert_mm_grouped(
    const __nv_bfloat16 *__restrict__ x, const uint8_t *__restrict__ weights,
    const int32_t *__restrict__ items, const int32_t *__restrict__ members,
    const int32_t *__restrict__ counts, void *__restrict__ output,
    uint32_t output_rows, uint32_t physical_k, uint32_t logical_k,
    uint32_t input_stride, uint32_t top_k, uint32_t experts,
    uint32_t weight_type, uint32_t shared_expert_id,
    uint32_t input_per_route, uint32_t output_bf16, uint32_t route_tile,
    uint32_t groups_per_item, uint32_t *status) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    if (__ldg(counts + 2)) {
        if (threadIdx.x == 0) atomicOr(status, 1u);
        return;
    }
    const uint32_t item = blockIdx.y / groups_per_item;
    if (item >= (uint32_t)__ldg(counts)) return;
    const uint32_t group_offset = (blockIdx.y % groups_per_item) * 4u;
    const int32_t expert_id = __ldg(items + 3u * item);
    const uint32_t first = (uint32_t)__ldg(items + 3u * item + 1u);
    const uint32_t count = (uint32_t)__ldg(items + 3u * item + 2u);
    const uint32_t out_first = blockIdx.x * LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA;
    uint32_t route[4] = {0u, 0u, 0u, 0u};
    uint32_t active[4] = {0u, 0u, 0u, 0u};
    for (uint32_t r = 0; r < 4u; ++r) {
        const uint32_t offset = group_offset + r;
        active[r] = offset < count && offset < route_tile;
        if (active[r]) route[r] = (uint32_t)__ldg(members + first + offset);
    }
    if (expert_id == (int32_t)shared_expert_id) {
        if (threadIdx.x == 0)
            for (uint32_t r = 0; r < 4u; ++r)
                if (active[r])
                    for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
                        const uint32_t out_row = out_first + t;
                        if (out_row >= output_rows) break;
                        const uint64_t at = (uint64_t)route[r] * output_rows + out_row;
                        if (output_bf16) static_cast<__nv_bfloat16 *>(output)[at] = __float2bfloat16_rn(0.0f);
                        else static_cast<float *>(output)[at] = 0.0f;
                    }
        return;
    }
    if (expert_id < 0 || (uint32_t)expert_id >= experts) {
        if (threadIdx.x == 0) atomicOr(status, 1u);
        return;
    }
    const uint64_t row_bytes = (uint64_t)(physical_k / 256u) *
        (weight_type == LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS ? 66u : 84u);
    const uint8_t *row_weights[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA];
    uint32_t valid_out[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA];
    for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
        const uint32_t out_row = out_first + t;
        valid_out[t] = out_row < output_rows;
        row_weights[t] = valid_out[t] ? weights +
            ((uint64_t)(uint32_t)expert_id * output_rows + out_row) * row_bytes : weights;
    }
    float sums[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA][4] = {};
    for (uint32_t k = threadIdx.x; k < physical_k; k += blockDim.x) {
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
            if (!valid_out[t]) continue;
            const float wv = weight_type == LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS
                ? iq2_xxs_value(row_weights[t], k) : q2_k_value(row_weights[t], k);
            for (uint32_t r = 0; r < 4u; ++r) {
                if (!active[r]) continue;
                const uint32_t input_row = input_per_route ? route[r] : route[r] / top_k;
                const __nv_bfloat16 *row_x = x + (uint64_t)input_row * input_stride;
                const float xv = k < logical_k ? __bfloat162float(row_x[k]) : 0.0f;
                sums[t][r] = fmaf(xv, wv, sums[t][r]);
            }
        }
    }
    for (int offset = 16; offset; offset >>= 1)
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t)
            for (uint32_t r = 0; r < 4u; ++r)
                sums[t][r] += __shfl_down_sync(0xffffffffu, sums[t][r], offset);
    __shared__ float warp_sum[4][LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA][4];
    if (lane == 0)
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t)
            for (uint32_t r = 0; r < 4u; ++r)
                warp_sum[warp][t][r] = sums[t][r];
    __syncthreads();
    if (warp == 0)
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t)
            for (uint32_t r = 0; r < 4u; ++r) {
                float total = lane < 4u ? warp_sum[lane][t][r] : 0.0f;
                for (int offset = 2; offset; offset >>= 1)
                    total += __shfl_down_sync(0xffffffffu, total, offset);
                if (lane == 0 && active[r] && valid_out[t]) {
                    const uint64_t at = (uint64_t)route[r] * output_rows + out_first + t;
                    if (output_bf16) static_cast<__nv_bfloat16 *>(output)[at] = __float2bfloat16_rn(total);
                    else static_cast<float *>(output)[at] = total;
                }
            }
}

/* Grouped16/64-route prefill decodes each lane's original expert bytes into MMA
 * component registers, with XOR-swizzled activations. Raw 256-element blocks
 * retain two async stages and four K64 uses; no shared dequantized planes. */
template<bool PIPELINED,int BM=PREFILL_M,int BN=PREFILL_N>
__global__ void qwen4exp_q2_expert_mm_grouped_register_prefill(
    const __nv_bfloat16 *__restrict__ x,const uint8_t *__restrict__ weights,
    const int32_t *__restrict__ items,const int32_t *__restrict__ members,
    const int32_t *__restrict__ counts,void *__restrict__ output,
    uint32_t output_rows,uint32_t physical_k,uint32_t logical_k,
    uint32_t input_stride,uint32_t top_k,uint32_t experts,
    uint32_t weight_type,uint32_t shared_expert_id,uint32_t input_per_route,
    uint32_t output_bf16,uint32_t route_tile,uint32_t groups_per_item,
    uint32_t *status) {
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
    if(expert_id<0||(uint32_t)expert_id>=experts) {
        if(tid==0)atomicOr(status,1u);
        return;
    }

    const uint64_t row_bytes=(uint64_t)(physical_k/256u)*
        (weight_type==LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS?66u:84u);
    const uint8_t *expert_weights=weights+(uint64_t)(uint32_t)expert_id*output_rows*row_bytes;
    extern __shared__ __align__(32) unsigned char shared_bytes[];
    __nv_bfloat16 *sx=reinterpret_cast<__nv_bfloat16*>(shared_bytes);
    constexpr int x_stages=PIPELINED?PREFILL_STAGES:1;
    uint8_t *compressed=reinterpret_cast<uint8_t*>(sx+x_stages*BM*PREFILL_K);
    lie_spark_decode::tile16<true,NT> acc[MT];
    for(int mi=0;mi<MT;++mi)acc[mi].clear();

    const uint32_t k_tiles=(physical_k+PREFILL_K-1u)/PREFILL_K;
    const uint32_t weight_blocks=physical_k/256u;
    int next_tile=0,queued=0;
    if constexpr(PIPELINED) {
        queue_route_x_tile_uncommitted<BM,THREADS>(x,sx,route,active,logical_k,
            input_stride,top_k,input_per_route,0u,tid);
        queue_expert_block_tile_uncommitted<BN,THREADS>(expert_weights,row_bytes,weight_type,
            out_first,output_rows,0u,compressed,0u,tid);
        asm volatile("cp.async.commit_group;" ::: "memory");
        ++next_tile;++queued;
        if(next_tile<(int)k_tiles) {
            queue_route_x_tile_uncommitted<BM,THREADS>(x,
                sx+(size_t)BM*PREFILL_K,route,active,logical_k,
                input_stride,top_k,input_per_route,PREFILL_K,tid);
            asm volatile("cp.async.commit_group;" ::: "memory");
            ++next_tile;++queued;
        }
    }
    for(uint32_t tile_index=0;tile_index<k_tiles;++tile_index) {
        const uint32_t k0=tile_index*PREFILL_K;
        const uint32_t stage=PIPELINED?(tile_index%PREFILL_STAGES):0u;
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
        const uint32_t weight_stage=(tile_index/4u)%PREFILL_WEIGHT_STAGES;
        if constexpr(PIPELINED) {
            if(next_tile<(int)k_tiles) {
                queue_route_x_tile_uncommitted<BM,THREADS>(x,
                    sx+(size_t)(next_tile%PREFILL_STAGES)*BM*PREFILL_K,
                    route,active,logical_k,input_stride,top_k,input_per_route,
                    (uint32_t)next_tile*PREFILL_K,tid);
                if(tile_index%4u==0u&&tile_index/4u+1u<weight_blocks)
                    queue_expert_block_tile_uncommitted<BN,THREADS>(expert_weights,row_bytes,
                        weight_type,out_first,output_rows,tile_index/4u+1u,
                        compressed,(tile_index/4u+1u)%PREFILL_WEIGHT_STAGES,tid);
                asm volatile("cp.async.commit_group;" ::: "memory");
                ++next_tile;
                ++queued;
            }
        }
        __syncthreads();
        for(int kb=0;kb<PREFILL_K;kb+=16) {
            auto source=[&](int nr,int kc) {
                const uint32_t row=(uint32_t)(wn*(BN/WN)+nr),col=k0+(uint32_t)kc;
                if(out_first+row>=output_rows||col>=physical_k)return 0.f;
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
            const auto fragment=lie_spark_decode::tile16<true,NT>::template decode_source<3>(source,kb);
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

__global__ void qwen4exp_iq2_gate_up_grouped(
    const __nv_bfloat16 *__restrict__ x,
    const uint8_t *__restrict__ gate_weights,
    const uint8_t *__restrict__ up_weights,
    const int32_t *__restrict__ items, const int32_t *__restrict__ members,
    const int32_t *__restrict__ counts, __nv_bfloat16 *__restrict__ output,
    uint32_t output_rows, uint32_t physical_k, uint32_t input_stride,
    uint32_t top_k, uint32_t experts, uint32_t shared_expert_id,
    float swiglu_limit, uint32_t route_tile, uint32_t groups_per_item,
    uint32_t *status) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    if (__ldg(counts + 2)) {
        if (threadIdx.x == 0) atomicOr(status, 1u);
        return;
    }
    const uint32_t item = blockIdx.y / groups_per_item;
    if (item >= (uint32_t)__ldg(counts)) return;
    const uint32_t group_offset = (blockIdx.y % groups_per_item) * 4u;
    const int32_t expert_id = __ldg(items + 3u * item);
    const uint32_t first = (uint32_t)__ldg(items + 3u * item + 1u);
    const uint32_t count = (uint32_t)__ldg(items + 3u * item + 2u);
    const uint32_t out_first = blockIdx.x * LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA;
    uint32_t route[4] = {0u, 0u, 0u, 0u};
    uint32_t active[4] = {0u, 0u, 0u, 0u};
    for (uint32_t r = 0; r < 4u; ++r) {
        const uint32_t offset = group_offset + r;
        active[r] = offset < count && offset < route_tile;
        if (active[r]) route[r] = (uint32_t)__ldg(members + first + offset);
    }
    if (expert_id == (int32_t)shared_expert_id) {
        if (threadIdx.x == 0)
            for (uint32_t r = 0; r < 4u; ++r)
                if (active[r])
                    for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
                        const uint32_t out_row = out_first + t;
                        if (out_row >= output_rows) break;
                        output[(uint64_t)route[r] * output_rows + out_row] = __float2bfloat16_rn(0.0f);
                    }
        return;
    }
    if (expert_id < 0 || (uint32_t)expert_id >= experts) {
        if (threadIdx.x == 0) atomicOr(status, 1u);
        return;
    }
    const uint64_t row_bytes = (uint64_t)(physical_k / 256u) * 66u;
    const uint8_t *gate_row[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA];
    const uint8_t *up_row[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA];
    uint32_t valid_out[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA];
    for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
        const uint32_t out_row = out_first + t;
        valid_out[t] = out_row < output_rows;
        const uint64_t weight_row = (uint64_t)(uint32_t)expert_id * output_rows + out_row;
        gate_row[t] = valid_out[t] ? gate_weights + weight_row * row_bytes : gate_weights;
        up_row[t] = valid_out[t] ? up_weights + weight_row * row_bytes : up_weights;
    }
    float gate_sum[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA][4] = {};
    float up_sum[LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA][4] = {};
    for (uint32_t k = threadIdx.x; k < physical_k; k += blockDim.x)
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t) {
            if (!valid_out[t]) continue;
            const float gv = iq2_xxs_value(gate_row[t], k);
            const float uv = iq2_xxs_value(up_row[t], k);
            for (uint32_t r = 0; r < 4u; ++r) {
                if (!active[r]) continue;
                const uint32_t token = route[r] / top_k;
                const float xv = __bfloat162float(x[(uint64_t)token * input_stride + k]);
                gate_sum[t][r] = fmaf(xv, gv, gate_sum[t][r]);
                up_sum[t][r] = fmaf(xv, uv, up_sum[t][r]);
            }
        }
    for (int offset = 16; offset; offset >>= 1)
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t)
            for (uint32_t r = 0; r < 4u; ++r) {
                gate_sum[t][r] += __shfl_down_sync(0xffffffffu, gate_sum[t][r], offset);
                up_sum[t][r] += __shfl_down_sync(0xffffffffu, up_sum[t][r], offset);
            }
    __shared__ float warp_gate[4][LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA][4];
    __shared__ float warp_up[4][LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA][4];
    if (lane == 0)
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t)
            for (uint32_t r = 0; r < 4u; ++r) {
                warp_gate[warp][t][r] = gate_sum[t][r];
                warp_up[warp][t][r] = up_sum[t][r];
            }
    __syncthreads();
    if (warp == 0)
        for (uint32_t t = 0; t < LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA; ++t)
            for (uint32_t r = 0; r < 4u; ++r) {
                float g = lane < 4u ? warp_gate[lane][t][r] : 0.0f;
                float u = lane < 4u ? warp_up[lane][t][r] : 0.0f;
                for (int offset = 2; offset; offset >>= 1) {
                    g += __shfl_down_sync(0xffffffffu, g, offset);
                    u += __shfl_down_sync(0xffffffffu, u, offset);
                }
                if (lane == 0 && active[r] && valid_out[t]) {
                    const float value = swiglu(g, u, swiglu_limit);
                    output[(uint64_t)route[r] * output_rows + out_first + t] =
                        __float2bfloat16_rn(value);
                }
            }
}

/* Fused grouped IQ2_XXS gate/up prefill.16/64 routes reuse weight fragments
 * across one/four M16 tiles, skipping wholly inactive row tiles. Each original 256-element gate/up source block is
 * prefetched into two shared stages and reused across four K64 slices. */
template<bool PIPELINED,int BM=PREFILL_M,int BN=PREFILL_N>
__global__ void qwen4exp_iq2_gate_up_grouped_register_prefill(
    const __nv_bfloat16 *__restrict__ x,const uint8_t *__restrict__ gate_weights,
    const uint8_t *__restrict__ up_weights,const int32_t *__restrict__ items,
    const int32_t *__restrict__ members,const int32_t *__restrict__ counts,
    __nv_bfloat16 *__restrict__ output,uint32_t output_rows,uint32_t physical_k,
    uint32_t input_stride,uint32_t top_k,uint32_t experts,uint32_t shared_expert_id,
    float swiglu_limit,uint32_t route_tile,uint32_t groups_per_item,uint32_t *status) {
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
        for(int at=tid;at<BM*BN;at+=THREADS) {
            const uint32_t r=(uint32_t)at/BN;
            const uint32_t col=out_first+(uint32_t)at%BN;
            if(active[r]&&col<output_rows)
                output[(uint64_t)route[r]*output_rows+col]=__float2bfloat16_rn(0.f);
        }
        return;
    }
    if(expert_id<0||(uint32_t)expert_id>=experts) {
        if(tid==0)atomicOr(status,1u);
        return;
    }

    const uint64_t row_bytes=(uint64_t)(physical_k/256u)*66u;
    const uint8_t *expert_gate=gate_weights+(uint64_t)(uint32_t)expert_id*output_rows*row_bytes;
    const uint8_t *expert_up=up_weights+(uint64_t)(uint32_t)expert_id*output_rows*row_bytes;
    extern __shared__ __align__(32) unsigned char shared_bytes[];
    __nv_bfloat16 *sx=reinterpret_cast<__nv_bfloat16*>(shared_bytes);
    constexpr int x_stages=PIPELINED?PREFILL_STAGES:1;
    uint8_t *compressed_gate=reinterpret_cast<uint8_t*>(sx+x_stages*BM*PREFILL_K);
    uint8_t *compressed_up=compressed_gate;
    if constexpr(PIPELINED)
        compressed_up+=PREFILL_WEIGHT_STAGES*BN*PREFILL_WEIGHT_STRIDE;
    lie_spark_decode::tile16<true,NT> gate_acc[MT],up_acc[MT];
    for(int mi=0;mi<MT;++mi) {gate_acc[mi].clear();up_acc[mi].clear();}

    const uint32_t k_tiles=(physical_k+PREFILL_K-1u)/PREFILL_K;
    const uint32_t weight_blocks=physical_k/256u;
    int next_tile=0,queued=0;
    if constexpr(PIPELINED) {
        queue_route_x_tile_uncommitted<BM,THREADS>(x,sx,route,active,physical_k,
            input_stride,top_k,0u,0u,tid);
        queue_expert_block_tile_uncommitted<BN,THREADS>(expert_gate,row_bytes,
            LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS,out_first,output_rows,0u,
            compressed_gate,0u,tid);
        queue_expert_block_tile_uncommitted<BN,THREADS>(expert_up,row_bytes,
            LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS,out_first,output_rows,0u,
            compressed_up,0u,tid);
        asm volatile("cp.async.commit_group;" ::: "memory");
        ++next_tile;++queued;
        if(next_tile<(int)k_tiles) {
            queue_route_x_tile_uncommitted<BM,THREADS>(x,
                sx+(size_t)BM*PREFILL_K,route,active,physical_k,
                input_stride,top_k,0u,PREFILL_K,tid);
            asm volatile("cp.async.commit_group;" ::: "memory");
            ++next_tile;++queued;
        }
    }
    for(uint32_t tile_index=0;tile_index<k_tiles;++tile_index) {
        const uint32_t k0=tile_index*PREFILL_K;
        const uint32_t stage=PIPELINED?(tile_index%PREFILL_STAGES):0u;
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
                    sx+(size_t)(next_tile%PREFILL_STAGES)*BM*PREFILL_K,
                    route,active,physical_k,input_stride,top_k,0u,
                    (uint32_t)next_tile*PREFILL_K,tid);
                if(tile_index%4u==0u&&tile_index/4u+1u<weight_blocks) {
                    const uint32_t next_weight=(tile_index/4u+1u)%PREFILL_WEIGHT_STAGES;
                    queue_expert_block_tile_uncommitted<BN,THREADS>(expert_gate,row_bytes,
                        LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS,out_first,output_rows,
                        tile_index/4u+1u,compressed_gate,next_weight,tid);
                    queue_expert_block_tile_uncommitted<BN,THREADS>(expert_up,row_bytes,
                        LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS,out_first,output_rows,
                        tile_index/4u+1u,compressed_up,next_weight,tid);
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
                ++next_tile;
                ++queued;
            }
        }
        const uint32_t weight_stage=(tile_index/4u)%PREFILL_WEIGHT_STAGES;
        __syncthreads();
        for(int kb=0;kb<PREFILL_K;kb+=16) {
            for(uint32_t matrix=0;matrix<2u;++matrix) {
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
                const auto fragment=lie_spark_decode::tile16<true,NT>::template decode_source<3>(source,kb);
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

static lie_status expert_enqueue_impl(
    const lie_cuda_qwen4exp_expert_args *a, lie_error *e, bool clear_status) {
    lie_cuda_qwen4exp_expert_sizes sizes;
    lie_status st = lie_cuda_qwen4exp_expert_validate(a, &sizes, e);
    if (st != LIE_OK) return st;
    cudaStream_t stream = static_cast<cudaStream_t>(a->stream);
    if (clear_status) {
        st = cuda_result(cudaMemsetAsync(a->status.data, 0, sizeof(uint32_t), stream), e);
        if (st != LIE_OK) return st;
    }
    if (a->grouped_prefill) {
        const uint32_t route_tile = sizes.route_plan.tile;
        const uint32_t bm=route_tile==64u?64u:16u;
        const uint32_t bn=lie_spark_grouped_prefill_width(route_tile,a->output_rows);
        const uint32_t groups_per_item =
            (route_tile + bm - 1u) / bm;
        const bool input_aligned=(a->input_stride%8u)==0u&&
            ((uintptr_t)a->x.data%16u)==0u;
        const bool weights_aligned=a->weight_type==LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS?
            ((uintptr_t)a->weights.data%2u)==0u:
            ((uintptr_t)a->weights.data%4u)==0u;
        const bool aligned=input_aligned&&weights_aligned;
        const size_t shared_bytes=(size_t)(aligned?PREFILL_STAGES:1u)*bm*PREFILL_K*sizeof(__nv_bfloat16)+
            (aligned?(size_t)PREFILL_WEIGHT_STAGES*bn*PREFILL_WEIGHT_STRIDE:0u);
        auto launch=[&](auto block_rows,auto block_columns) {
            constexpr int BM=decltype(block_rows)::value,BN=decltype(block_columns)::value;
            constexpr int THREADS=(BM==64&&BN==128?8:4)*32;
            if(aligned)qwen4exp_q2_expert_mm_grouped_register_prefill<true,BM,BN><<<
                dim3(sizes.grid_output, sizes.grid_groups),THREADS,shared_bytes,stream>>>(
                static_cast<const __nv_bfloat16 *>(a->x.data),
                static_cast<const uint8_t *>(a->weights.data),
                static_cast<const int32_t *>(a->route_plan.items.data),
                static_cast<const int32_t *>(a->route_plan.members.data),
                static_cast<const int32_t *>(a->route_plan.counts.data), a->output.data,
                a->output_rows, a->physical_k, a->logical_k, a->input_stride,
                a->top_k, a->experts, a->weight_type, a->shared_expert_id,
                a->input_per_route, a->output_bf16, route_tile, groups_per_item,
                static_cast<uint32_t *>(a->status.data));
            else qwen4exp_q2_expert_mm_grouped_register_prefill<false,BM,BN><<<
                dim3(sizes.grid_output, sizes.grid_groups),THREADS,shared_bytes,stream>>>(
                static_cast<const __nv_bfloat16 *>(a->x.data),
                static_cast<const uint8_t *>(a->weights.data),
                static_cast<const int32_t *>(a->route_plan.items.data),
                static_cast<const int32_t *>(a->route_plan.members.data),
                static_cast<const int32_t *>(a->route_plan.counts.data), a->output.data,
                a->output_rows, a->physical_k, a->logical_k, a->input_stride,
                a->top_k, a->experts, a->weight_type, a->shared_expert_id,
                a->input_per_route, a->output_bf16, route_tile, groups_per_item,
                static_cast<uint32_t *>(a->status.data));
        };
        if(bm==64u) {
            if(bn==128u)launch(std::integral_constant<int,64>{},std::integral_constant<int,128>{});
            else launch(std::integral_constant<int,64>{},std::integral_constant<int,64>{});
        } else launch(std::integral_constant<int,16>{},std::integral_constant<int,64>{});
    } else {
        const bool input_aligned=(a->input_stride%8u)==0u&&
            ((uintptr_t)a->x.data%16u)==0u;
        const bool weights_aligned=a->weight_type==LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS?
            ((uintptr_t)a->weights.data%2u)==0u:
            ((uintptr_t)a->weights.data%4u)==0u;
        const bool aligned=input_aligned&&weights_aligned;
        const size_t shared_bytes=aligned?
            ((size_t)PREFILL_STAGES*PREFILL_M*PREFILL_K*sizeof(__nv_bfloat16)+
             (size_t)PREFILL_WEIGHT_STAGES*PREFILL_N*PREFILL_WEIGHT_STRIDE):
            ((size_t)PREFILL_M*PREFILL_K*sizeof(__nv_bfloat16));
        if(aligned)qwen4exp_q2_expert_mm_register_decode<true><<<
            dim3(sizes.grid_output,sizes.grid_rows),PREFILL_THREADS,shared_bytes,stream>>>(
            static_cast<const __nv_bfloat16 *>(a->x.data),
            static_cast<const uint8_t *>(a->weights.data),
            static_cast<const int32_t *>(a->expert_ids.data),a->output.data,
            a->output_rows,a->physical_k,a->logical_k,a->input_stride,
            a->experts,a->top_k,a->weight_type,a->shared_expert_id,
            a->input_per_route,a->output_bf16,static_cast<uint32_t *>(a->status.data));
        else qwen4exp_q2_expert_mm_register_decode<false><<<
            dim3(sizes.grid_output,sizes.grid_rows),PREFILL_THREADS,shared_bytes,stream>>>(
            static_cast<const __nv_bfloat16 *>(a->x.data),
            static_cast<const uint8_t *>(a->weights.data),
            static_cast<const int32_t *>(a->expert_ids.data),a->output.data,
            a->output_rows,a->physical_k,a->logical_k,a->input_stride,
            a->experts,a->top_k,a->weight_type,a->shared_expert_id,
            a->input_per_route,a->output_bf16,static_cast<uint32_t *>(a->status.data));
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

extern "C" lie_status lie_cuda_qwen4exp_gate_up_enqueue(
    const lie_cuda_qwen4exp_gate_up_args *a, lie_error *e) {
    lie_cuda_qwen4exp_gate_up_sizes sizes;
    lie_status st = lie_cuda_qwen4exp_gate_up_validate(a, &sizes, e);
    if (st != LIE_OK) return st;
    cudaStream_t stream = static_cast<cudaStream_t>(a->stream);
    st = cuda_result(cudaMemsetAsync(a->status.data, 0, sizeof(uint32_t), stream), e);
    if (st != LIE_OK) return st;
    if (a->grouped_prefill) {
        const uint32_t route_tile = sizes.route_plan.tile;
        const uint32_t bm=route_tile==64u?64u:16u;
        const uint32_t bn=lie_spark_grouped_prefill_width(route_tile,a->output_rows);
        const uint32_t groups_per_item =
            (route_tile + bm - 1u) / bm;
        bool aligned=(a->input_stride%8u)==0u&&
            ((uintptr_t)a->x.data%16u)==0u&&
            ((uintptr_t)a->gate_weights.data%2u)==0u&&
            ((uintptr_t)a->up_weights.data%2u)==0u;
        if(aligned) {
            static thread_local bool ready[2][2]={};
            bool &configured=ready[bm==64u][bn==128u];
            if(!configured) {
                const size_t requested=((size_t)PREFILL_STAGES*bm*PREFILL_K*sizeof(__nv_bfloat16))+
                    2u*PREFILL_WEIGHT_STAGES*bn*PREFILL_WEIGHT_STRIDE;
                const cudaError_t code=cudaFuncSetAttribute(
                    bn==128u?qwen4exp_iq2_gate_up_grouped_register_prefill<true,64,128>:
                        bm==64u?qwen4exp_iq2_gate_up_grouped_register_prefill<true,64,64>:
                            qwen4exp_iq2_gate_up_grouped_register_prefill<true,16,64>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,(int)requested);
                if(code==cudaSuccess)configured=true;
                else {(void)cudaGetLastError();aligned=false;}
            }
        }
        const size_t shared_bytes=(size_t)(aligned?PREFILL_STAGES:1u)*bm*PREFILL_K*sizeof(__nv_bfloat16)+
            (aligned?2u*PREFILL_WEIGHT_STAGES*bn*PREFILL_WEIGHT_STRIDE:0u);
        auto launch=[&](auto block_rows,auto block_columns) {
            constexpr int BM=decltype(block_rows)::value,BN=decltype(block_columns)::value;
            constexpr int THREADS=(BM==64&&BN==128?8:4)*32;
            if(aligned)qwen4exp_iq2_gate_up_grouped_register_prefill<true,BM,BN><<<
                dim3(sizes.grid_output, sizes.grid_groups),THREADS,shared_bytes,stream>>>(
                static_cast<const __nv_bfloat16 *>(a->x.data),
                static_cast<const uint8_t *>(a->gate_weights.data),
                static_cast<const uint8_t *>(a->up_weights.data),
                static_cast<const int32_t *>(a->route_plan.items.data),
                static_cast<const int32_t *>(a->route_plan.members.data),
                static_cast<const int32_t *>(a->route_plan.counts.data),
                static_cast<__nv_bfloat16 *>(a->output.data), a->output_rows,
                a->physical_k, a->input_stride, a->top_k, a->experts,
                a->shared_expert_id, a->swiglu_limit, route_tile, groups_per_item,
                static_cast<uint32_t *>(a->status.data));
            else qwen4exp_iq2_gate_up_grouped_register_prefill<false,BM,BN><<<
                dim3(sizes.grid_output, sizes.grid_groups),THREADS,shared_bytes,stream>>>(
                static_cast<const __nv_bfloat16 *>(a->x.data),
                static_cast<const uint8_t *>(a->gate_weights.data),
                static_cast<const uint8_t *>(a->up_weights.data),
                static_cast<const int32_t *>(a->route_plan.items.data),
                static_cast<const int32_t *>(a->route_plan.members.data),
                static_cast<const int32_t *>(a->route_plan.counts.data),
                static_cast<__nv_bfloat16 *>(a->output.data), a->output_rows,
                a->physical_k, a->input_stride, a->top_k, a->experts,
                a->shared_expert_id, a->swiglu_limit, route_tile, groups_per_item,
                static_cast<uint32_t *>(a->status.data));
        };
        if(bm==64u) {
            if(bn==128u)launch(std::integral_constant<int,64>{},std::integral_constant<int,128>{});
            else launch(std::integral_constant<int,64>{},std::integral_constant<int,64>{});
        } else launch(std::integral_constant<int,16>{},std::integral_constant<int,64>{});
    } else {
        bool aligned=(a->input_stride%8u)==0u&&
            ((uintptr_t)a->x.data%16u)==0u&&
            ((uintptr_t)a->gate_weights.data%2u)==0u&&
            ((uintptr_t)a->up_weights.data%2u)==0u;
        const size_t requested=(size_t)PREFILL_STAGES*PREFILL_M*PREFILL_K*
            sizeof(__nv_bfloat16)+
            (size_t)2u*PREFILL_WEIGHT_STAGES*PREFILL_N*PREFILL_WEIGHT_STRIDE;
        if(aligned) {
            static thread_local bool configured=false;
            if(!configured) {
                const cudaError_t code=cudaFuncSetAttribute(
                    qwen4exp_iq2_gate_up_register_decode,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,(int)requested);
                if(code==cudaSuccess)configured=true;
                else {(void)cudaGetLastError();aligned=false;}
            }
        }
        if(aligned)qwen4exp_iq2_gate_up_register_decode<<<
            dim3(sizes.grid_output,sizes.grid_rows),PREFILL_THREADS,requested,stream>>>(
            static_cast<const __nv_bfloat16 *>(a->x.data),
            static_cast<const uint8_t *>(a->gate_weights.data),
            static_cast<const uint8_t *>(a->up_weights.data),
            static_cast<const int32_t *>(a->expert_ids.data),
            static_cast<__nv_bfloat16 *>(a->output.data),a->output_rows,
            a->physical_k,a->input_stride,a->top_k,a->experts,
            a->shared_expert_id,a->swiglu_limit,
            static_cast<uint32_t *>(a->status.data));
        else qwen4exp_iq2_gate_up<<<
            dim3((a->output_rows+LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA-1u)/
                 LIE_CUDA_QWEN4EXP_OUTPUT_ROWS_PER_CTA,sizes.grid_rows),
            128,0,stream>>>(
            static_cast<const __nv_bfloat16 *>(a->x.data),
            static_cast<const uint8_t *>(a->gate_weights.data),
            static_cast<const uint8_t *>(a->up_weights.data),
            static_cast<const int32_t *>(a->expert_ids.data),
            static_cast<__nv_bfloat16 *>(a->output.data), a->output_rows,
            a->physical_k, a->input_stride, a->top_k, a->experts,
            a->shared_expert_id, a->swiglu_limit,
            static_cast<uint32_t *>(a->status.data));
    }
    return cuda_result(cudaGetLastError(), e);
}
