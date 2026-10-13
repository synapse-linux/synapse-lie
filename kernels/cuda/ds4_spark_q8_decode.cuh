// SPDX-License-Identifier: MIT
// Derived from matrixfede/ds4@31a4f814eb0c1c653d5ca1a3ca9e68ffa6aac29e,
// ds4_qwen4_cuda.cuh: matvec_q8 and matvec_q8_split.
// Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE.
#ifndef LIE_DS4_SPARK_Q8_DECODE_CUH
#define LIE_DS4_SPARK_Q8_DECODE_CUH
#include "ds4_spark_decode.cuh"
#include "q8_decode_layout.cuh"

namespace lie_ds4_spark {
// Preserve the source's eight quants/lane, two iterations in flight, native
// F16 scale after the dot and XOR reduction. Only the activation/output loan
// types, input stride and immutable device guard differ from the source.
template<unsigned ROWS, bool OUTPUT_F32, bool GUARDED, bool PACKED=false>
__global__ void matvec_q8(void *out, const char *w, const B *x,
        unsigned T, unsigned K, unsigned M, uint64_t stride,
        unsigned input_stride, const unsigned *guard,
        const uint8_t *codes=nullptr, const uint16_t *scales=nullptr,
        unsigned padded_n=0u) {
    if constexpr (GUARDED) if (*guard) return;
    const unsigned row = blockIdx.x*4+threadIdx.x/32, lane = threadIdx.x&31;
    if (row >= M) return;
    const char *wr = PACKED ? nullptr : w+(uint64_t)row*stride;
    float acc[ROWS] = {};
    #pragma unroll 2
    for (unsigned i = lane*8; i < K; i += 256) {
        // Only the source address differs: original signed codes and native
        // F16 scales remain exact. Lane ownership, eight-value dot, K order
        // and source reduction are shared by both storage layouts.
        const uint64_t at = (uint64_t)(i/32)*padded_n+row;
        const char *b = PACKED ? nullptr : wr+(i/32)*34;
        const float scale = __half2float(PACKED ?
            reinterpret_cast<const __half *>(scales)[at] : *(const __half *)b);
        const uint16_t *q = PACKED ?
            reinterpret_cast<const uint16_t *>(codes+lie_q8_layout::code_block(row,i/32u,K/32u,padded_n)*32u+i%32u) :
            (const uint16_t *)(b+2+i%32);
        const unsigned q01 = q[0], q23 = q[1], q45 = q[2], q67 = q[3];
        #pragma unroll
        for (unsigned t = 0; t < ROWS; t++) if (t < T) {
            const float4 v = input4(x+(uint64_t)t*input_stride+i);
            const float4 u = input4(x+(uint64_t)t*input_stride+i+4);
            float part = (float)(int8_t)q01*v.x;
            part += (float)(int8_t)(q01>>8)*v.y;
            part += (float)(int8_t)q23*v.z;
            part += (float)(int8_t)(q23>>8)*v.w;
            part += (float)(int8_t)q45*u.x;
            part += (float)(int8_t)(q45>>8)*u.y;
            part += (float)(int8_t)q67*u.z;
            part += (float)(int8_t)(q67>>8)*u.w;
            acc[t] += part*scale;
        }
    }
    #pragma unroll
    for (unsigned t = 0; t < ROWS; t++) if (t < T) {
        const float v = sum(acc[t]);
        if (!lane) {
            if constexpr (OUTPUT_F32) ((float *)out)[(uint64_t)t*M+row] = v;
            else ((B *)out)[(uint64_t)t*M+row] = __float2bfloat16_rn(v);
        }
    }
}

// Source short/wide policy: eight warps share a row, interleaved K traversal,
// warp partials combined in source order. No cross-CTA scratch or host wait.
template<unsigned ROWS, bool OUTPUT_F32, bool GUARDED, bool PACKED=false>
__global__ void matvec_q8_split(void *out, const char *w, const B *x,
        unsigned T, unsigned K, unsigned M, uint64_t stride,
        unsigned input_stride, const unsigned *guard,
        const uint8_t *codes=nullptr, const uint16_t *scales=nullptr,
        unsigned padded_n=0u) {
    if constexpr (GUARDED) if (*guard) return;
    const unsigned row = blockIdx.x, warp = threadIdx.x/32, lane = threadIdx.x&31;
    __shared__ float part[8][ROWS];
    const char *wr = PACKED ? nullptr : w+(uint64_t)row*stride;
    float acc[ROWS] = {};
    for (unsigned i = (warp*32+lane)*8; i < K; i += 2048) {
        // Only the source address differs: original signed codes and native
        // F16 scales remain exact. Lane ownership, eight-value dot, K order
        // and source reduction are shared by both storage layouts.
        const uint64_t at = (uint64_t)(i/32)*padded_n+row;
        const char *b = PACKED ? nullptr : wr+(i/32)*34;
        const float scale = __half2float(PACKED ?
            reinterpret_cast<const __half *>(scales)[at] : *(const __half *)b);
        const uint16_t *q = PACKED ?
            reinterpret_cast<const uint16_t *>(codes+lie_q8_layout::code_block(row,i/32u,K/32u,padded_n)*32u+i%32u) :
            (const uint16_t *)(b+2+i%32);
        const unsigned q01 = q[0], q23 = q[1], q45 = q[2], q67 = q[3];
        #pragma unroll
        for (unsigned t = 0; t < ROWS; t++) if (t < T) {
            const float4 v = input4(x+(uint64_t)t*input_stride+i);
            const float4 u = input4(x+(uint64_t)t*input_stride+i+4);
            float p = (float)(int8_t)q01*v.x;
            p += (float)(int8_t)(q01>>8)*v.y;
            p += (float)(int8_t)q23*v.z;
            p += (float)(int8_t)(q23>>8)*v.w;
            p += (float)(int8_t)q45*u.x;
            p += (float)(int8_t)(q45>>8)*u.y;
            p += (float)(int8_t)q67*u.z;
            p += (float)(int8_t)(q67>>8)*u.w;
            acc[t] += p*scale;
        }
    }
    #pragma unroll
    for (unsigned t = 0; t < ROWS; t++) if (t < T) {
        const float v = sum(acc[t]);
        if (!lane) part[warp][t] = v;
    }
    __syncthreads();
    if (threadIdx.x < T) {
        float v = 0;
        #pragma unroll
        for (unsigned k = 0; k < 8; k++) v += part[k][threadIdx.x];
        if constexpr (OUTPUT_F32) ((float *)out)[(uint64_t)threadIdx.x*M+row] = v;
        else ((B *)out)[(uint64_t)threadIdx.x*M+row] = __float2bfloat16_rn(v);
    }
}
}
#endif
