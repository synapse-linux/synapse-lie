// SPDX-License-Identifier: MIT
// Shared FFN pointwise stage from antirez/ds4 b3f50180
// (ds41_moe_batch, ds41_shared_down_batch and rocm/ds4_rocm_output.cuh).
// Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE.
#include "deepseek41_ffn_internal.h"
#include "deepseek41_bf16.hpp"

namespace {
__global__ void shared_swiglu(float *mid, const float *gate, const float *up, uint32_t values) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= values)
        return;
    constexpr float limit = LIE_DEEPSEEK41_SWIGLU_LIMIT;
    const float g = fminf(gate[i], limit);
    const float u = fminf(fmaxf(up[i], -limit), limit);
    mid[i] = lie::deepseek41_hip::bf16((g / (1.0f + expf(-g))) * u);
}
}

extern "C" bool lie_hip_deepseek41_ffn_swiglu(lie_gpu_launch_grid grid, uint32_t rows,
    const lie_deepseek41_ffn_buffers *b, void *stream) {
    hipLaunchKernelGGL(shared_swiglu, dim3(grid.x), dim3(grid.threads), 0, static_cast<hipStream_t>(stream),
        static_cast<float *>(b->shared_middle.data), static_cast<const float *>(b->shared_gate_result.data),
        static_cast<const float *>(b->shared_up_result.data), rows * LIE_DEEPSEEK41_EXPERT_WIDTH);
    return hipGetLastError() == hipSuccess;
}
