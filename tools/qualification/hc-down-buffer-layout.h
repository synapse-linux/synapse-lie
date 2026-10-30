/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_HC_DOWN_BUFFER_LAYOUT_H
#define LIE_QUALIFICATION_HC_DOWN_BUFFER_LAYOUT_H
#include <stdbool.h>
#include <stdint.h>

#define LIE_HCD_BUFFER_M UINT32_C(320)
#define LIE_HCD_BUFFER_T UINT32_C(2048)
#define LIE_HCD_BUFFER_K UINT32_C(10240)
#define LIE_HCD_BUFFER_W_BYTES (LIE_HCD_BUFFER_M * LIE_HCD_BUFFER_K * 2u)
#define LIE_HCD_BUFFER_X_BYTES (LIE_HCD_BUFFER_T * LIE_HCD_BUFFER_K * 2u)

#if defined(__HIPCC__)
#define LIE_HCD_BUFFER_HD __host__ __device__ __forceinline__
#else
#define LIE_HCD_BUFFER_HD inline
#endif
/* Only after the existing C17 fixed-surface owner accepts the exact envelope.
 * These are byte offsets within the original operand, never narrowed pointers. */
static LIE_HCD_BUFFER_HD uint32_t lie_hcd_buffer_row_offset(
    uint32_t row, uint32_t column) {
    return (row * LIE_HCD_BUFFER_K + column) * 2u;
}
static LIE_HCD_BUFFER_HD uint32_t lie_hcd_buffer_stage_offset(
    uint32_t row_offset, uint32_t k0) {
    return row_offset + k0 * 2u;
}
#undef LIE_HCD_BUFFER_HD

/* Independent admissibility of one complete 16-byte packet; refusal leaves out
 * untouched. The CPU mapping test also compares the original 64-bit formula. */
static inline bool lie_hcd_buffer_offset(unsigned role, uint32_t row,
    uint32_t column, uint32_t *out) {
    if (!out || role > 1 || row >= (role ? LIE_HCD_BUFFER_T : LIE_HCD_BUFFER_M) ||
        column > LIE_HCD_BUFFER_K - 8u || column % 8u) return false;
    *out = lie_hcd_buffer_row_offset(row, column);
    return true;
}
#endif
