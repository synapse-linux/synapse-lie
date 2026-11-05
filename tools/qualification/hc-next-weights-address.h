/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_HC_NEXT_WEIGHTS_ADDRESS_H
#define LIE_QUALIFICATION_HC_NEXT_WEIGHTS_ADDRESS_H
#include <stdbool.h>
#include <stdint.h>

/* Original F32 coefficients: [4 output streams][4 input streams][2560].
 * This describes an existing borrowed tensor, never a packed/narrowed mirror. */
#define LIE_HNW_HIDDEN UINT32_C(2560)
#define LIE_HNW_STREAMS UINT32_C(4)
#define LIE_HNW_BYTES UINT32_C(163840)
/* Installed gfx1151 raw-buffer descriptor convention already qualified by
 * q2_code_address.hpp. Raw b128 loads preserve all four 32-bit payloads. */
#define LIE_HNW_RESOURCE_FLAGS UINT32_C(0x31004000)

#if defined(__HIPCC__)
#define LIE_HNW_HD __host__ __device__ __forceinline__
#else
#define LIE_HNW_HD inline
#endif
#ifdef __cplusplus
#define LIE_HNW_ALIGNOF alignof
#else
#define LIE_HNW_ALIGNOF _Alignof
#endif
/* Device caller follows the unchanged C17 hidden2560/four-stream span gate.
 * The base remains a full 64-bit pointer; only the proven relative index is32. */
static LIE_HNW_HD uint32_t lie_hnw_byte_offset(uint32_t output, uint32_t stream,
                                             uint32_t element, uint32_t hidden) {
    return ((output * LIE_HNW_STREAMS + stream) * hidden + element) * 4u;
}
#undef LIE_HNW_HD

/* Coordinate proof only, not a lifetime or GPU-admission owner. Refusal leaves
 * the output unchanged. A packet is four consecutive original float bits. */
static inline bool lie_hnw_offset_make(uint32_t output, uint32_t stream,
                                       uint32_t element, uint32_t *out) {
    if (!out || (uintptr_t)out % LIE_HNW_ALIGNOF(uint32_t) ||
        output >= LIE_HNW_STREAMS || stream >= LIE_HNW_STREAMS ||
        element >= LIE_HNW_HIDDEN || element % 4u)
        return false;
    const uint32_t offset = lie_hnw_byte_offset(output, stream, element, LIE_HNW_HIDDEN);
    if (offset > LIE_HNW_BYTES - 16u || offset % 16u) return false;
    *out = offset;
    return true;
}
#undef LIE_HNW_ALIGNOF
#endif
