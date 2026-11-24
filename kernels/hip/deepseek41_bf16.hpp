// SPDX-License-Identifier: MIT
// BF16 boundary from antirez/ds4 b3f50180, ds4_deepseek41_cuda.cuh.
// Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE.
#ifndef LIE_HIP_DEEPSEEK41_BF16_HPP
#define LIE_HIP_DEEPSEEK41_BF16_HPP
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace lie::deepseek41_hip {
__device__ __forceinline__ float bf16(float value) {
    uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7f800000u) != 0x7f800000u)
        bits += 0x7fffu + ((bits >> 16) & 1u);
    return __uint_as_float(bits & 0xffff0000u);
}
}
#endif
