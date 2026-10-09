// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Synapse contributors.
// Shared FP32 numerical operations. Exp/div follow the independently retained
// Triton NVIDIA lowering at f797708c0626e5f9840ca5b0a98790e2c7cb09ad;
// normalization preserves the existing native instruction/rounding bindings.
// See third_party/triton-f797708c-pipeline/LICENSE and
// docs/CUDA-TRITON-F32-SOURCE.md. No compiler code is linked here.
// Rounding to BF16 belongs to callers at the original operation boundaries.
#pragma once
#include <cuda_runtime.h>

namespace lie_triton_f32 {
__device__ __forceinline__ float exp(float x) {
    // b.f32_val(log2e) followed by FP32 mul and nvvm.ex2.approx.f32.
    float scaled=__fmul_rn(x,0x1.715476p+0f),out;
    asm("ex2.approx.f32 %0,%1;" : "=f"(out) : "f"(scaled));
    return out;
}
__device__ __forceinline__ float divide(float numerator,float denominator) {
    float out;
    asm("div.full.f32 %0,%1,%2;" : "=f"(out) : "f"(numerator),"f"(denominator));
    return out;
}
__device__ __forceinline__ float sqrt_approx_ftz(float x) {
    float out;
    asm("sqrt.approx.ftz.f32 %0,%1;" : "=f"(out) : "f"(x));
    return out;
}
// Keep both normalization sequences explicit. HC/RMS uses the existing fused
// mean; PLE gate/convolution and attention preparation/pooling use the
// original separate division and epsilon addition. Selected generated-kernel
// correspondence remains an independent acceptance gate.
__device__ __forceinline__ float inverse_rms_fma(float total,float reciprocal_dims,float epsilon) {
    return divide(1.f,sqrt_approx_ftz(__fmaf_rn(total,reciprocal_dims,epsilon)));
}
__device__ __forceinline__ float inverse_rms_divide(float total,float dims,float epsilon) {
    return divide(1.f,sqrt_approx_ftz(__fadd_rn(divide(total,dims),epsilon)));
}
__device__ __forceinline__ float sigmoid(float x) {
    return divide(1.f,__fadd_rn(1.f,exp(-x)));
}
__device__ __forceinline__ float silu(float x) {
    return divide(x,__fadd_rn(1.f,exp(-x)));
}
} // namespace lie_triton_f32
