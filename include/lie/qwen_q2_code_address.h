/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_Q2_CODE_ADDRESS_H
#define LIE_QWEN_Q2_CODE_ADDRESS_H
#include <stdbool.h>
#include <stdint.h>

/* One original Q2_K expert. Logical K640 retains physical K768 padding.
 * These are source-layout bounds, not a model allocation/lifetime proof. */
#define LIE_Q2_CODE_M UINT32_C(2560)
#define LIE_Q2_CODE_K UINT32_C(640)
#define LIE_Q2_CODE_ROW_BYTES UINT32_C(252)
#define LIE_Q2_CODE_EXPERT_BYTES UINT32_C(645120)
#define LIE_Q2_CODE_RESOURCE_FLAGS UINT32_C(0x31004000)

#if defined(__HIPCC__)
#define LIE_Q2_CODE_HD __host__ __device__ __forceinline__
#else
#define LIE_Q2_CODE_HD inline
#endif
/* Device use follows the checked private fixed-shape entry. Only a bounded
 * expert-relative offset is 32-bit; the expert base stays a 64-bit pointer. */
static LIE_Q2_CODE_HD uint32_t lie_q2_code_offset(uint32_t row, uint32_t group,
                                                uint32_t half) {
    return row * LIE_Q2_CODE_ROW_BYTES + (group / 8) * 84 + 16 +
           ((group % 8) / 4) * 32 + half * 16;
}
#undef LIE_Q2_CODE_HD

/* Refusal preserves *out. This proves coordinates only, not pointer ownership. */
static inline bool lie_q2_code_offset_make(uint32_t row, uint32_t group,
                                         uint32_t half, uint32_t *out) {
    if (!out || row >= LIE_Q2_CODE_M || group >= LIE_Q2_CODE_K / 32 || half > 1)
        return false;
    const uint32_t value = lie_q2_code_offset(row, group, half);
    if (value > LIE_Q2_CODE_EXPERT_BYTES - 16 || value % 4)
        return false;
    *out = value;
    return true;
}
#endif
