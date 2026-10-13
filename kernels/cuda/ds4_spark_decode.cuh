// SPDX-License-Identifier: MIT
// Derived from matrixfede/ds4 spark-top5-experts@31a4f814eb0c1c653d5ca1a3ca9e68ffa6aac29e,
// ds4_qwen4_cuda.cuh: value4, sum, matvec_f16_split and hc_mix.
// Copyright (c) 2026 The ds4.c authors. Retain third_party/ds4-spark-top5/LICENSE.
// The pinned, unmodified source and the boundary adaptations are recorded there.
#ifndef LIE_DS4_SPARK_DECODE_CUH
#define LIE_DS4_SPARK_DECODE_CUH
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace lie_ds4_spark {
using B = __nv_bfloat16;

__device__ __forceinline__ float sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}
__device__ __forceinline__ float rounded(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// Keep upstream's four-weight vector loads. TYPE=1 is original F16;
// TYPE=8 is original Q8_0, including its F16 block scale.
template<unsigned TYPE>
__device__ __forceinline__ float4 value4(const char *row, unsigned i) {
    if constexpr (TYPE == 1) {
        const uint2 bits = *(const uint2 *)(row+i*2);
        const float2 a = __half22float2(*(__half2 *)&bits.x);
        const float2 b = __half22float2(*(__half2 *)&bits.y);
        return make_float4(a.x,a.y,b.x,b.y);
    } else {
        const char *b = row+(i/32)*34;
        const float scale = __half2float(*(const __half *)b);
        const uint16_t *q = (const uint16_t *)(b+2+i%32);
        return make_float4((float)(int8_t)q[0]*scale,(float)(int8_t)(q[0]>>8)*scale,
                          (float)(int8_t)q[1]*scale,(float)(int8_t)(q[1]>>8)*scale);
    }
}
template<unsigned TYPE>
__device__ __forceinline__ float value(const char *row, unsigned i) {
    if constexpr (TYPE == 1) return __half2float(((const __half *)row)[i]);
    else {
        const char *b = row+(i/32)*34;
        return __half2float(*(const __half *)b)*(float)((const int8_t *)(b+2))[i%32];
    }
}

__device__ __forceinline__ float4 input4(const float *x) {
    return *(const float4 *)x;
}
__device__ __forceinline__ float4 input4(const B *x) {
    const uint2 bits = *(const uint2 *)x;
    const float2 a = __bfloat1622float2(*(const __nv_bfloat162 *)&bits.x);
    const float2 b = __bfloat1622float2(*(const __nv_bfloat162 *)&bits.y);
    return make_float4(a.x,a.y,b.x,b.y);
}

// Upstream matvec_f16_split, with only the activation loader generalized to
// LIE's BF16 loan. CTA geometry, vector width, K traversal and both reductions
// remain upstream's. The float instantiation is the unconverted source path.
template<unsigned ROWS, class Input>
__global__ void matvec_f16_split(float *out, const char *w, const Input *x,
        unsigned T, unsigned K, unsigned M, uint64_t stride) {
    const unsigned row = blockIdx.x, warp = threadIdx.x/32, lane = threadIdx.x&31;
    __shared__ float part[8][ROWS];
    const char *wr = w+(uint64_t)row*stride;
    float a[ROWS] = {};
    for (unsigned i = (warp*32+lane)*4; i < K; i += 1024) {
        const float4 v = value4<1>(wr,i);
        #pragma unroll
        for (unsigned t = 0; t < ROWS; t++) if (t < T) {
            const float4 xv = input4(x+(uint64_t)t*K+i);
            a[t] += v.x*xv.x; a[t] += v.y*xv.y; a[t] += v.z*xv.z; a[t] += v.w*xv.w;
        }
    }
    #pragma unroll
    for (unsigned t = 0; t < ROWS; t++) if (t < T) {
        const float v = sum(a[t]);
        if (!lane) part[warp][t] = v;
    }
    __syncthreads();
    if (threadIdx.x < T) {
        float v = 0;
        #pragma unroll
        for (unsigned k = 0; k < 8; k++) v += part[k][threadIdx.x];
        out[(uint64_t)threadIdx.x*M+row] = v;
    }
}

// Upstream hc_mix: one warp per hidden dimension, eight lanes per stream,
// shared rank activations, four-wide original-weight loads, XOR reductions.
// LIE's preceding activation/injection operator already writes the activated
// BF16 loan. Keep that boundary and the BF16 gate/product/output boundaries;
// change neither original weight bytes nor the upstream parallel structure.
// up_output is an optional diagnostic loan, unused in normal execution.
template<unsigned TYPE>
__global__ void hc_mix(B *out, const B *xn, const B *lo, const char *up,
        unsigned E, unsigned hc, unsigned rank, uint64_t rb, B *up_output) {
    const unsigned d = blockIdx.x * 4 + threadIdx.x / 32, tok = blockIdx.y;
    __shared__ __align__(16) float activated[512];
    for (unsigned r = threadIdx.x; r < rank; r += blockDim.x)
        activated[r] = __bfloat162float(lo[(uint64_t)tok*rank+r]);
    __syncthreads();
    if (d >= E) return;
    const unsigned lane = threadIdx.x & 31, stream = lane / 8, l = lane % 8;
    float a = 0;
    if (stream < hc) {
        const char *row = up+((uint64_t)stream*E+d)*rb;
        if (!(TYPE == 1 ? (uintptr_t)row&7 : 0)) {
            for (unsigned r = l*4; r < rank; r += 32) {
                const float4 w = value4<TYPE>(row,r), v = *(const float4 *)(activated+r);
                a += w.x*v.x; a += w.y*v.y; a += w.z*v.z; a += w.w*v.w;
            }
        } else {
            for (unsigned r = l; r < rank; r += 8)
                a += value<TYPE>(row,r) * activated[r];
        }
    }
    for (unsigned off = 1; off <= 4; off *= 2) a += __shfl_xor_sync(0xffffffff, a, off);
    const uint64_t index = ((uint64_t)tok * hc + stream) * E + d;
    a = rounded(a);
    if (up_output && !l && stream < hc) up_output[index] = __float2bfloat16_rn(a);
    const float gate = rounded(1.f / (1.f + expf(-a)));
    float v = stream < hc ? rounded(gate * __bfloat162float(xn[index])) : 0;
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 16);
    if (!lane) out[(uint64_t)tok * E + d] = __float2bfloat16_rn(v / hc);
}
}
#endif
