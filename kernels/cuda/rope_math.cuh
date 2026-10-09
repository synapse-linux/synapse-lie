// SPDX-License-Identifier: MIT AND Apache-2.0
// Selected rotary arithmetic from TensorFold glue.py/attention.py at
// 17c73e189f5e6a5304cda7ea37f086f9c49b4788, following the initial MIT
// numerical port at 191188075bca56a7c71074a79375eb4c1cb22e1c.
// Copyright (c) 2026 TensorFold contributors; Copyright (c) 2026 Synapse contributors.
// Retain third_party/TensorFold-LICENSE and tensorfold-v061-path/{LICENSE,NOTICE}.
// Native math binding/rounding stays explicit; installed Triton/NVIDIA
// instruction and library correspondence remains a deferred acceptance gate.
#pragma once
#include <cuda_runtime.h>

namespace lie_rope {
__device__ __forceinline__ float rotate(float value,float partner,long long position,
                                      float frequency,bool upper) {
    const float angle=__fmul_rn(static_cast<float>(position),frequency);
    const float term=__fmul_rn(partner,sinf(angle));
    return __fmaf_rn(value,cosf(angle),upper?term:-term);
}
/* The selected original SM121 preparation specialization carries adjacent
 * rotary channels through mul.f32x2 then fma.rn.f32x2. Pooling has the same
 * source expression. Keep separate angle/trigonometric inputs and the caller's
 * FP32/BF16 boundary. */
__device__ __forceinline__ void rotate_pair(const float *value,const float *partner,
    const long long *position,const float *frequency,bool upper,float *out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    float angle0=__fmul_rn(static_cast<float>(position[0]),frequency[0]);
    float angle1=__fmul_rn(static_cast<float>(position[1]),frequency[1]);
    float sin0=sinf(angle0),sin1=sinf(angle1),cos0=cosf(angle0),cos1=cosf(angle1);
    unsigned long long partners=(unsigned long long)__float_as_uint(partner[0])|
        ((unsigned long long)__float_as_uint(partner[1])<<32);
    unsigned long long sins=(unsigned long long)__float_as_uint(sin0)|
        ((unsigned long long)__float_as_uint(sin1)<<32);
    unsigned long long values=(unsigned long long)__float_as_uint(value[0])|
        ((unsigned long long)__float_as_uint(value[1])<<32);
    unsigned long long coss=(unsigned long long)__float_as_uint(cos0)|
        ((unsigned long long)__float_as_uint(cos1)<<32);
    unsigned long long term,result;
    asm volatile("mul.f32x2 %0, %1, %2;" : "=l"(term) : "l"(partners),"l"(sins));
    if(!upper)term^=0x8000000080000000ull;
    asm volatile("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(result) : "l"(values),"l"(coss),"l"(term));
    out[0]=__uint_as_float((unsigned)result);
    out[1]=__uint_as_float((unsigned)(result>>32));
#else
    out[0]=rotate(value[0],partner[0],position[0],frequency[0],upper);
    out[1]=rotate(value[1],partner[1],position[1],frequency[1],upper);
#endif
}
} // namespace lie_rope
