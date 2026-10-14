// SPDX-License-Identifier: MIT AND Apache-2.0
// Adapted from TensorFold17c73e189f5e6a5304cda7ea37f086f9c49b4788,
// qmm_frag.cuh::pair (feature/dgx-spark@89eb38d9). Retain TensorFold-LICENSE
// and third_party/tensorfold-v061-path/{LICENSE,NOTICE}.
#pragma once
#include <stdint.h>
namespace lie_q8_bf16 {
// Two adjacent signed Q8 bytes -> exact BF16 pair, with no scalar F32 CVT.
// BF16 0x4300|low7 is exactly128+low7. Subtract128 for nonnegative
// bytes and256 for negative bytes, producing every integer in[-128,127].
// Per-half sign changes only the subtraction constant; scales stay F16.
__device__ __forceinline__ uint32_t pair(uint16_t bytes) {
    const uint32_t lanes=(bytes&255u)|((uint32_t)(bytes&0xff00u)<<8u);
    const uint32_t values=(lanes&0x007f007fu)|0x43004300u;
    const uint32_t offsets=(lanes&0x00800080u)|0x43004300u;
    uint32_t result;
#if __CUDA_ARCH__ >= 900
    asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(result) : "r"(values), "r"(offsets));
#else
    const uint32_t negative=offsets|0x80008000u;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(result)
        : "r"(values), "r"(0x3f803f80u), "r"(negative));
#endif
    return result;
}
}
