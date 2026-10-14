// SPDX-License-Identifier: MIT
// Imported from matrixfede/ds4@31a4f814eb0c1c653d5ca1a3ca9e68ffa6aac29e,
// ds4_qwen4_cuda.cuh::matvec_q4. Copyright (c) 2026 The ds4.c authors.
// See third_party/ds4-spark-top5/LICENSE. Original Q4_0 bytes, K traversal,
// nibble order, eight-value dot and XOR reduction are preserved. Only BF16
// input/stride, optional BF16 output and immutable guard adapt LIE's loans.
#ifndef LIE_DS4_SPARK_Q4_DECODE_CUH
#define LIE_DS4_SPARK_Q4_DECODE_CUH
#include "ds4_spark_decode.cuh"
namespace lie_ds4_spark {
__device__ __forceinline__ float4 q4_input4(const B *x) {
    if(!((uintptr_t)x&7u))return input4(x);
    return make_float4(__bfloat162float(x[0]),__bfloat162float(x[1]),
        __bfloat162float(x[2]),__bfloat162float(x[3]));
}
template<unsigned ROWS, bool OUTPUT_F32, bool GUARDED>
__global__ void matvec_q4(void *out, const char *w, const B *x,
        unsigned T, unsigned K, unsigned M, uint64_t stride,
        unsigned input_stride, const unsigned *guard) {
    if constexpr (GUARDED) if (*guard) return;
    const unsigned row = blockIdx.x*4+threadIdx.x/32, lane = threadIdx.x&31;
    if (row >= M) return;
    const char *wr = w+(uint64_t)row*stride;
    float acc[ROWS] = {};
    const unsigned sub = (lane&3)*4;
    #pragma unroll 2
    for (unsigned blk = lane>>2; blk < K/32; blk += 8) {
        const char *b = wr+(uint64_t)blk*18;
        const float scale = __half2float(*(const __half *)b);
        const uint16_t *q = (const uint16_t *)(b+2+sub);
        const unsigned q0 = q[0], q1 = q[1];
        const float l0 = (float)((int)(q0&15)-8), h0 = (float)((int)((q0>>4)&15)-8);
        const float l1 = (float)((int)((q0>>8)&15)-8), h1 = (float)((int)((q0>>12)&15)-8);
        const float l2 = (float)((int)(q1&15)-8), h2 = (float)((int)((q1>>4)&15)-8);
        const float l3 = (float)((int)((q1>>8)&15)-8), h3 = (float)((int)((q1>>12)&15)-8);
        const unsigned i = blk*32+sub;
        #pragma unroll
        for (unsigned t = 0; t < ROWS; t++) if (t < T) {
            const float4 v = q4_input4(x+(uint64_t)t*input_stride+i);
            const float4 u = q4_input4(x+(uint64_t)t*input_stride+i+16);
            float part = l0*v.x;
            part += l1*v.y; part += l2*v.z; part += l3*v.w;
            part += h0*u.x; part += h1*u.y; part += h2*u.z; part += h3*u.w;
            acc[t] += part*scale;
        }
    }
    #pragma unroll
    for (unsigned t = 0; t < ROWS; t++) if (t < T) {
        const float v = sum(acc[t]);
        if (!lane) {
            if constexpr (OUTPUT_F32) static_cast<float *>(out)[(uint64_t)t*M+row] = v;
            else static_cast<B *>(out)[(uint64_t)t*M+row] = __float2bfloat16_rn(v);
        }
    }
}

}
#endif
