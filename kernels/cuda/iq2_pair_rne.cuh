// SPDX-License-Identifier: MIT
// Native independent RN-even F32->BF16 conversions, packed in original order.
// PTX cvt places its first source in the upper half: pass high before low.
#pragma once
#include <stdint.h>
namespace lie_iq2_pair_rne {
__device__ __forceinline__ uint32_t pack(float low,float high) {
    uint32_t word;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(word) : "f"(low),"f"(high));
    return word;
}
} // namespace lie_iq2_pair_rne
