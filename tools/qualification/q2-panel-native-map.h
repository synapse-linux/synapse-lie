/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q2_PANEL_NATIVE_MAP_H
#define LIE_QUALIFY_Q2_PANEL_NATIVE_MAP_H
#include "q2-weight-panel-map.h"
#if defined(__HIPCC__) || defined(__CUDACC__)
#define LIE_Q2_NATIVE_HD __host__ __device__
#else
#define LIE_Q2_NATIVE_HD
#endif
/* Native scalar Q2_K/Q8_1 dot products read one original code word, four
 * original scale bytes and the original half2 bits. Reuse the qualified
 * permutation; do not reconstruct/dequantize an 84-byte block in registers.
 * Device callers must first validate the existing exact source/shape/loan.
 * original_block retains the original expert/row/K stride, including K768. */
static inline LIE_Q2_NATIVE_HD size_t lie_q2_panel_native_code(
        size_t original_block, unsigned code_word) {
    return 4*lie_q2_weight_panel_word(original_block*21+4+code_word);
}
static inline LIE_Q2_NATIVE_HD size_t lie_q2_panel_native_scales(size_t original_block) {
    return 4*lie_q2_weight_panel_word(original_block*21);
}
static inline LIE_Q2_NATIVE_HD size_t lie_q2_panel_native_dm(size_t original_block) {
    return 4*lie_q2_weight_panel_word(original_block*21+20);
}
typedef struct {
    size_t code, scales, dm;
} lie_q2_panel_native_offsets;
/* Checked host/fixture entry; refusal leaves output unchanged. This is byte
 * addressing only, not source admission, a launcher or a numerical oracle. */
static inline bool lie_q2_panel_native_offsets_make(unsigned experts, unsigned expert,
        unsigned row, unsigned superblock, unsigned code_word,
        lie_q2_panel_native_offsets *out) {
    size_t extent=0;
    if(!out||!lie_q2_weight_panel_extent(experts,&extent)||expert>=experts||
       row>=LIE_Q2_PANEL_M||superblock>=3||code_word>=16)return false;
    const size_t block=((size_t)expert*LIE_Q2_PANEL_M+row)*3+superblock;
    const lie_q2_panel_native_offsets value={lie_q2_panel_native_code(block,code_word),
        lie_q2_panel_native_scales(block),lie_q2_panel_native_dm(block)};
    if(value.code>extent-4||value.scales>extent-16||value.dm>extent-4)return false;
    *out=value;return true;
}
#undef LIE_Q2_NATIVE_HD
#endif
