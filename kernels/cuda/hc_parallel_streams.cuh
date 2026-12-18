// SPDX-License-Identifier: MIT AND Apache-2.0
// Retained fixed2048 prefill schedules from the native Spark build 7382bac21.
// TensorFold-derived write/norm. Keep third_party/tensorfold-v061-path/LICENSE and NOTICE.
#pragma once
#include "bf16_vector.cuh"
#include "hc_reduce.cuh"
#include <cuda_fp16.h>

namespace lie_hc_parallel_streams {
using B = __nv_bfloat16;
constexpr unsigned H = 2560u, S = 4u, ROW_THREADS = 128u, THREADS = S * ROW_THREADS;
constexpr unsigned TILES = H / 512u, CHUNKS = H / 256u;

__device__ __forceinline__ float gamma(const lie_cuda_qwen4exp_tensor_view &v, uint64_t i) {
    if(v.type == LIE_GGUF_F32) return ((const float *)v.encoded.data)[i];
    if(v.type == LIE_GGUF_F16) return __half2float(((const __half *)v.encoded.data)[i]);
    if(v.type == LIE_GGUF_BF16) return __bfloat162float(((const B *)v.encoded.data)[i]);
    const uint8_t *p = (const uint8_t *)v.encoded.data + (i / 32u) * 34u;
    return __half2float(*(const __half *)p) * (float)((const int8_t *)(p + 2u))[i % 32u];
}

__device__ __forceinline__ float4 gamma4(const lie_cuda_qwen4exp_tensor_view &v, uint64_t i) {
    if(v.type == LIE_GGUF_F32)
        return lie_bf16_vector::load_float4((const float *)v.encoded.data + i);
    if(v.type == LIE_GGUF_F16 || v.type == LIE_GGUF_BF16) {
        const uint2 bits = lie_bf16_vector::load4((const B *)v.encoded.data + i);
        if(v.type == LIE_GGUF_F16)
            return make_float4(__half2float(__ushort_as_half((unsigned short)bits.x)),
                __half2float(__ushort_as_half((unsigned short)(bits.x >> 16))),
                __half2float(__ushort_as_half((unsigned short)bits.y)),
                __half2float(__ushort_as_half((unsigned short)(bits.y >> 16))));
        return make_float4(lie_bf16_vector::component(bits,0),lie_bf16_vector::component(bits,1),
            lie_bf16_vector::component(bits,2),lie_bf16_vector::component(bits,3));
    }
    // Complete four-channel groups cannot cross a Q8_0 K32 block.
    const uint8_t *block = (const uint8_t *)v.encoded.data + (i / 32u) * 34u;
    const int8_t *q = (const int8_t *)(block + 2u + i % 32u);
    const float scale = __half2float(*(const __half *)block);
    return make_float4(__fmul_rn(scale,(float)q[0]),__fmul_rn(scale,(float)q[1]),
        __fmul_rn(scale,(float)q[2]),__fmul_rn(scale,(float)q[3]));
}

__device__ __forceinline__ unsigned fused_pair(unsigned input, unsigned gate, unsigned old) {
    unsigned result;
    asm("fma.rn.bf16x2 %0,%1,%2,%3;"
        :"=r"(result):"r"(input),"r"(gate),"r"(old));
    return result;
}

// H, Hout and normed have validated 16-byte bases. Four-channel groups
// remain eight-byte aligned. Gamma loans keep their existing scalar fallback.
__device__ __forceinline__ uint2 load_residual4(const B *p) {
    uint2 result;
    asm volatile("ld.global.v2.b32 {%0,%1},[%2];"
        :"=r"(result.x),"=r"(result.y):"l"(p):"memory");
    return result;
}
__device__ __forceinline__ void store_residual4(B *p, uint2 value) {
    asm volatile("st.global.v2.b32 [%0],{%1,%2};"
        ::"l"(p),"r"(value.x),"r"(value.y):"memory");
}

template<bool GROUPED, class Args>
__global__ __launch_bounds__(THREADS) void write_norm(
    Args a, lie_cuda_qwen4exp_hc_readout_args r) {
    if(*(const unsigned *)a.fault.data) return;
    const unsigned row = blockIdx.x, tid = threadIdx.x;
    __shared__ __align__(8) B branch[H];
    __shared__ float warp_sums[S][TILES * 4u], inverse[S];
    if constexpr(GROUPED) {
        // All threads produce independent coordinates and retain route order.
        for(unsigned position = tid; position < H / 4u; position += THREADS) {
            const unsigned first = position * 4u;
            float routed[4] = {0.f, 0.f, 0.f, 0.f};
            for(unsigned route = 0; route < 11u; ++route) {
                const float weight = ((const float *)a.route_weights.data)[(uint64_t)row * 11u + route];
                const uint64_t at = ((uint64_t)row * 11u + route) * H + first;
                const uint2 bits = lie_bf16_vector::load4((const B *)a.expert_outputs.data + at);
                #pragma unroll
                for(unsigned j = 0; j < 4u; ++j)
                    routed[j] = __fmaf_rn(lie_bf16_vector::component(bits,j),weight,routed[j]);
            }
            #pragma unroll
            for(unsigned j = 0; j < 4u; ++j) branch[first+j] = __float2bfloat16_rn(routed[j]);
        }
    } else if(tid < ROW_THREADS) {
        for(unsigned tile = 0; tile < TILES; ++tile) {
            const unsigned first = tile * 512u + tid * 4u;
            #pragma unroll
            for(unsigned j = 0; j < 4u; ++j)
                branch[first+j] = ((const B *)a.branch.data)[(uint64_t)row * H + first+j];
        }
    }
    __syncthreads();

    const unsigned stream = tid / ROW_THREADS, thread = tid % ROW_THREADS;
    const unsigned lane = thread & 31u, warp = thread / 32u;
    const B gate = ((const B *)a.inject.data)[(uint64_t)row * S + stream];
    float values[TILES][4];
    for(unsigned tile = 0; tile < TILES; ++tile) {
        const unsigned first = tile * 512u + thread * 4u;
        const uint64_t at = ((uint64_t)row * S + stream) * H + first;
        if constexpr(GROUPED) {
            const uint2 input = lie_bf16_vector::load_shared4(branch + first);
            const uint2 old = load_residual4((const B *)a.h.data + at);
            const unsigned gates = lie_bf16_vector::pack2(gate,gate);
            const uint2 result = make_uint2(fused_pair(input.x,gates,old.x),
                fused_pair(input.y,gates,old.y));
            store_residual4((B *)a.hout.data + at,result);
            #pragma unroll
            for(unsigned j = 0; j < 4u; ++j) values[tile][j] = lie_bf16_vector::component(result,j);
        } else {
            // Single-branch writeback rounds the BF16 product before addition.
            #pragma unroll
            for(unsigned j = 0; j < 4u; ++j) {
                const B old = ((const B *)a.h.data)[at+j];
                const B product = __float2bfloat16_rn(__bfloat162float(branch[first+j]) * __bfloat162float(gate));
                const B result = __float2bfloat16_rn(__bfloat162float(old) + __bfloat162float(product));
                ((B *)a.hout.data)[at+j] = result;
                values[tile][j] = __bfloat162float(result);
            }
        }
        float sum = __fmul_rn(values[tile][1],values[tile][1]);
        sum = __fmaf_rn(values[tile][0],values[tile][0],sum);
        sum = __fmaf_rn(values[tile][2],values[tile][2],sum);
        sum = __fmaf_rn(values[tile][3],values[tile][3],sum);
        for(unsigned offset = 16u; offset; offset >>= 1u)
            sum = __fadd_rn(sum,__shfl_xor_sync(0xffffffffu,sum,offset));
        if(!lane) warp_sums[stream][tile * 4u + warp] = sum;
    }
    __syncthreads();
    if(thread < CHUNKS)
        ((float *)a.pss.data)[((uint64_t)row * CHUNKS + thread) * S + stream] =
            __fadd_rn(warp_sums[stream][thread * 2u],warp_sums[stream][thread * 2u+1u]);
    if(!thread) {
        float total = 0.f;
        for(unsigned chunk = 0; chunk < CHUNKS; ++chunk)
            total = __fadd_rn(total,__fadd_rn(warp_sums[stream][chunk * 2u],warp_sums[stream][chunk * 2u+1u]));
        inverse[stream] = lie_hc_reduction::inverse_rms(total,1.f/(float)H,r.epsilon);
    }
    __syncthreads();

    for(unsigned tile = 0; tile < TILES; ++tile) {
        const uint64_t column = (uint64_t)stream * H + tile * 512u + thread * 4u;
        B *destination = (B *)r.normed.data + (uint64_t)row * S * H + column;
        if constexpr(GROUPED) {
            const float4 scales = gamma4(r.norm,column);
            const uint2 bits = make_uint2(
                lie_bf16_vector::scale_round_pair(values[tile][0],values[tile][1],
                    inverse[stream],scales.x,scales.y),
                lie_bf16_vector::scale_round_pair(values[tile][2],values[tile][3],
                    inverse[stream],scales.z,scales.w));
            store_residual4(destination,bits);
        } else {
            #pragma unroll
            for(unsigned j = 0; j < 4u; ++j)
                destination[j] = __float2bfloat16_rn(__fmul_rn(
                    __fmul_rn(values[tile][j],inverse[stream]),gamma(r.norm,column+j)));
        }
    }
}
}
