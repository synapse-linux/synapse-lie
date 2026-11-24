/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q2_PANEL_ROW_COORDINATES_H
#define LIE_QUALIFY_Q2_PANEL_ROW_COORDINATES_H
#include "q2-panel-native-load.h"
#if defined(__HIPCC__) || defined(__CUDACC__)
#define LIE_Q2_ROW_HD __host__ __device__
#else
#define LIE_Q2_ROW_HD
#endif
/* Closed native target only. A row is encoded once as row<<2; the unchanged
 * physical K loop adds its original superblock0..2. Unused low value3 is not
 * an admitted coordinate. All fields reuse the existing panel map, with no
 * decoded-value or Q8 activation arithmetic. The caller owns the same admitted
 * 512x2560x768 source/ID contract as the original Rows4 kernel. */
static inline LIE_Q2_ROW_HD uint32_t lie_q2_panel_row_encode(uint32_t expert,uint32_t row) {
    return (expert*LIE_Q2_PANEL_M+row)<<2;
}
static inline LIE_Q2_ROW_HD lie_q2_panel_load_addresses lie_q2_panel_row_load_make(
        uint32_t coordinate,uint32_t code_word) {
    const uint32_t row=coordinate>>2,kb=(coordinate&3u)*8u;
    const lie_q2_panel_load_addresses out={
        (uint32_t)(lie_q2_weight_panel_code(row,kb+(code_word/8u)*4u,(code_word/4u)&1u)+(code_word&3u)*4u),
        (uint32_t)lie_q2_weight_panel_scale(row,kb),
        (uint32_t)lie_q2_weight_panel_dm(row,kb)};
    return out;
}
#undef LIE_Q2_ROW_HD
#endif
