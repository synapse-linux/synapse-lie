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
} // namespace lie_rope
