// SPDX-License-Identifier: MIT
#ifndef LIE_QUALIFY_HC_DOWN_PACKED_LAYOUT_H
#define LIE_QUALIFY_HC_DOWN_PACKED_LAYOUT_H
#include <stdint.h>
#if defined(__HIPCC__)
#define LIE_HCD_PACKED_HD __host__ __device__
#else
#define LIE_HCD_PACKED_HD
#endif
// Permute whole original eight-half packets, never their contents. This is
// an LDS address, not a new weight representation or persistent model mirror.
LIE_HCD_PACKED_HD static inline uint32_t lie_hcd_packed_offset(
    uint32_t row, uint32_t column, uint32_t pitch) {
    return row * pitch + (column ^ ((row & 7u) << 3));
}
#undef LIE_HCD_PACKED_HD
#endif
