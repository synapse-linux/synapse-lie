// SPDX-License-Identifier: MIT
// Direct F16/F32 auxiliary projection over original GGUF weight bytes.
#include "lie/cuda_qwen4exp_scalar_mm.h"
#include "lie/gguf.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <type_traits>

namespace {
template<class Weight, bool OUTPUT_F32>
__global__ void scalar_mm(const __nv_bfloat16 *__restrict__ x,
                          const Weight *__restrict__ weights,
                          void *__restrict__ output,
                          uint32_t m, uint32_t n, uint32_t k, uint32_t stride) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t n0 = blockIdx.x * 4u + warp;
    const uint32_t m0 = blockIdx.y * 4u;
    const bool valid_n = n0 < n;
    float accum[4] = {0.f, 0.f, 0.f, 0.f};
    if (valid_n) {
        const Weight *row = weights + (uint64_t)n0 * k;
        for (uint32_t col = lane; col < k; col += 32u) {
            float w;
            if constexpr (std::is_same_v<Weight, float>) w = row[col];
            else w = __half2float(row[col]);
#pragma unroll
            for (uint32_t t = 0; t < 4u; ++t) {
                const uint32_t mr = m0 + t;
                if (mr < m) {
                    const float xv = __bfloat162float(x[(uint64_t)mr * stride + col]);
                    accum[t] = fmaf(xv, w, accum[t]);
                }
            }
        }
    }
#pragma unroll
    for (uint32_t t = 0; t < 4u; ++t)
        for (int offset = 16; offset; offset >>= 1)
            accum[t] += __shfl_down_sync(0xffffffffu, accum[t], offset);
    if (lane == 0 && valid_n) {
#pragma unroll
        for (uint32_t t = 0; t < 4u; ++t) {
            const uint32_t mr = m0 + t;
            if (mr < m) {
                const size_t at = (size_t)mr * n + n0;
                if constexpr (OUTPUT_F32) static_cast<float *>(output)[at] = accum[t];
                else static_cast<__nv_bfloat16 *>(output)[at] = __float2bfloat16_rn(accum[t]);
            }
        }
    }
}
static lie_status cuda_result(cudaError_t result, lie_error *e) {
    if (result == cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message, sizeof(e->message),
                         "Qwen4Exp scalar matmul enqueue failed: %s", cudaGetErrorString(result));
    return LIE_BACKEND_FAILED;
}
}

extern "C" lie_status lie_cuda_qwen4exp_scalar_mm_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *a, lie_error *e) {
    lie_cuda_qwen4exp_scalar_mm_sizes sizes;
    lie_status st = lie_cuda_qwen4exp_scalar_mm_validate(a, &sizes, e);
    if (st != LIE_OK) return st;
    const dim3 grid(sizes.grid_n, sizes.grid_m);
    cudaStream_t stream = static_cast<cudaStream_t>(a->stream);
    if (a->weight_type == LIE_GGUF_F32) {
        if (a->output_f32)
            scalar_mm<float, true><<<grid, 128, 0, stream>>>(static_cast<const __nv_bfloat16 *>(a->x.data),
                static_cast<const float *>(a->weights.data), a->output.data, a->m, a->n, a->k, a->input_stride);
        else
            scalar_mm<float, false><<<grid, 128, 0, stream>>>(static_cast<const __nv_bfloat16 *>(a->x.data),
                static_cast<const float *>(a->weights.data), a->output.data, a->m, a->n, a->k, a->input_stride);
    } else {
        if (a->output_f32)
            scalar_mm<__half, true><<<grid, 128, 0, stream>>>(static_cast<const __nv_bfloat16 *>(a->x.data),
                static_cast<const __half *>(a->weights.data), a->output.data, a->m, a->n, a->k, a->input_stride);
        else
            scalar_mm<__half, false><<<grid, 128, 0, stream>>>(static_cast<const __nv_bfloat16 *>(a->x.data),
                static_cast<const __half *>(a->weights.data), a->output.data, a->m, a->n, a->k, a->input_stride);
    }
    return cuda_result(cudaGetLastError(), e);
}
