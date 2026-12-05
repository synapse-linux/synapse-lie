// SPDX-License-Identifier: MIT
// Four independent warp outputs, vector-four K-stride128 and XOR reduction:
// matrixfede/ds4@31a4f814eb0c1c653d5ca1a3ca9e68ffa6aac29e,
// ds4_qwen4_cuda.cuh::moe_mv/value4 (third_party/ds4-spark-top5/LICENSE).
// Original Q4_K and corrected MXFP4 wire semantics: ggml facdc44a67da17df4433adcc468b424f48e9ded2
// (third_party/ggml-mtp-codec-{LICENSE,NOTICE,source.json}). C17 owns loans/order.
// BF16 activation/SwiGLU boundaries retain the existing TensorFold MIT leaf.
#include "cuda_qwen4exp_q4_experts_internal.h"
#include "bf16_vector.cuh"
#include "experts.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cmath>
namespace {
using B = __nv_bfloat16;
__device__ __forceinline__ unsigned code_word(const unsigned char *p) {
    /* Four bounded bytes, also safe for the odd-aligned 17-byte MX blocks. */
    return (unsigned)p[0] | ((unsigned)p[1] << 8) | ((unsigned)p[2] << 16) | ((unsigned)p[3] << 24);
}
__device__ __forceinline__ float4 q4_value4(const unsigned char *row, unsigned k) {
    const unsigned char *b = row + (k / 256) * 144, *s = b + 4;
    const unsigned j = k % 256, g = j / 32;
    const unsigned sc = g < 4 ? s[g] & 63u : (s[g + 4] & 15u) | ((s[g - 4] >> 6) << 4);
    const unsigned mn = g < 4 ? s[g + 4] & 63u : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
    const unsigned codes = code_word(b + 16 + (j / 64) * 32 + j % 32);
    const float ds = __fmul_rn(__half2float(__ushort_as_half((unsigned)b[0] | ((unsigned)b[1] << 8))), (float)sc);
    const float ms = __fmul_rn(__half2float(__ushort_as_half((unsigned)b[2] | ((unsigned)b[3] << 8))), (float)mn);
    float values[4];
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned code = (codes >> (i * 8 + (g & 1) * 4)) & 15u;
        values[i] = __fsub_rn(__fmul_rn(ds, (float)code), ms);
    }
    return make_float4(values[0], values[1], values[2], values[3]);
}
__device__ __forceinline__ float4 mx_value4(const unsigned char *row, unsigned k) {
    const unsigned char *b = row + (k / 32) * 17;
    const unsigned codes = code_word(b + 1 + k % 16);
    const unsigned bits = b[0] < 2 ? 0x00200000u << b[0] : ((unsigned)b[0] - 1u) << 23;
    float values[4];
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned code = (codes >> (i * 8 + (k % 32 / 16) * 4)) & 15u, mag = code & 7u;
        const int doubled = mag < 2 ? (int)mag : (int)((2u + (mag & 1u)) << ((mag >> 1) - 1));
        values[i] = __fmul_rn(__uint_as_float(bits), (float)(code & 8u ? -doubled : doubled));
    }
    return make_float4(values[0], values[1], values[2], values[3]);
}
__device__ __forceinline__ float reduce(float v) {
    for (unsigned d = 16; d; d >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, d));
    return v;
}
__global__ void gate_up(lie_cuda_qwen4exp_q4_experts_args a) {
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    const unsigned token = blockIdx.z, slot = blockIdx.y;
    if (a.upstream_status.data && *(const unsigned *)a.upstream_status.data) {
        if (!threadIdx.x) atomicOr((unsigned *)a.status.data, (unsigned)LIE_Q4_EXPERT_UPSTREAM);
        return;
    }
    const int id = ((const int *)a.expert_ids.data)[token * 11 + slot];
    float g = 0.f, u = 0.f;
    if (id >= 0 && id < 512) {
        const unsigned char *gate = (const unsigned char *)a.gate.encoded.data + ((size_t)id * 640 + row) * 1440;
        const unsigned char *up = (const unsigned char *)a.up.encoded.data + ((size_t)id * 640 + row) * 1440;
        const B *x = (const B *)a.x.data + (size_t)token * a.input_stride;
        for (unsigned k = lane * 4; k < 2560; k += 128) {
            const uint2 v = lie_bf16_vector::load4(x + k);
            const float4 gv = q4_value4(gate, k), uv = q4_value4(up, k);
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const float xv = lie_bf16_vector::component(v, j);
                g = __fmaf_rn(lie_bf16_vector::component(gv, j), xv, g);
                u = __fmaf_rn(lie_bf16_vector::component(uv, j), xv, u);
            }
        }
        g = reduce(g); u = reduce(u);
    }
    if (!lane) {
        float value = 0.f;
        if (id < 0 || id > 512) atomicOr((unsigned *)a.status.data, (unsigned)LIE_Q4_EXPERT_ID);
        else if (id != 512) {
            value = swiglu(g, u, a.swiglu_limit);
            if (!isfinite(g) || !isfinite(u) || !isfinite(value) || !isfinite(__bfloat162float(__float2bfloat16_rn(value)))) {
                atomicOr((unsigned *)a.status.data, (unsigned)LIE_Q4_EXPERT_NUMERIC); value = 0.f;
            }
        }
        ((B *)a.activations.data)[((size_t)token * 11 + slot) * 640 + row] = __float2bfloat16_rn(value);
    }
}
template<bool F32> __global__ void down(lie_cuda_qwen4exp_q4_experts_args a) {
    if (*(const unsigned *)a.status.data) return;
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    const unsigned token = blockIdx.z, slot = blockIdx.y;
    const int id = ((const int *)a.expert_ids.data)[token * 11 + slot];
    float value = 0.f;
    if (id >= 0 && id < 512) {
        const unsigned char *w = (const unsigned char *)a.down.encoded.data + ((size_t)id * 2560 + row) * 340;
        const B *x = (const B *)a.activations.data + ((size_t)token * 11 + slot) * 640;
        for (unsigned k = lane * 4; k < 640; k += 128) {
            const uint2 v = lie_bf16_vector::load4(x + k);
            const float4 wv = mx_value4(w, k);
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) value = __fmaf_rn(lie_bf16_vector::component(wv, j), lie_bf16_vector::component(v, j), value);
        }
        value = reduce(value);
    }
    if (!lane) {
        if (id < 0 || id > 512) atomicOr((unsigned *)a.status.data, (unsigned)LIE_Q4_EXPERT_ID);
        if (!isfinite(value) || (!F32 && !isfinite(__bfloat162float(__float2bfloat16_rn(value))))) {
            atomicOr((unsigned *)a.status.data, (unsigned)LIE_Q4_EXPERT_NUMERIC); value = 0.f;
        }
        const size_t at = ((size_t)token * 11 + slot) * 2560 + row;
        if constexpr (F32) ((float *)a.output.data)[at] = value;
        else ((B *)a.output.data)[at] = __float2bfloat16_rn(value);
    }
}
lie_status launched(lie_error *e) {
    cudaError_t c = cudaGetLastError();
    if (c == cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message, sizeof(e->message), "CUDA original Q4 experts failed: %s; drain queue", cudaGetErrorString(c));
    return LIE_BACKEND_FAILED;
}
}
extern "C" lie_status lie_cuda_qwen4exp_q4_gate_up_kernel(const lie_cuda_qwen4exp_q4_experts_args *a, lie_error *e) {
    gate_up<<<dim3(160, 11, a->rows), 128, 0, (cudaStream_t)a->stream>>>(*a);
    return launched(e);
}
extern "C" lie_status lie_cuda_qwen4exp_q4_down_kernel(const lie_cuda_qwen4exp_q4_experts_args *a, lie_error *e) {
    const dim3 grid(640, 11, a->rows);
    if (a->output_f32) down<true><<<grid, 128, 0, (cudaStream_t)a->stream>>>(*a);
    else down<false><<<grid, 128, 0, (cudaStream_t)a->stream>>>(*a);
    return launched(e);
}
