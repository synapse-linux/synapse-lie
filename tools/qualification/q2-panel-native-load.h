/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q2_PANEL_NATIVE_LOAD_H
#define LIE_QUALIFY_Q2_PANEL_NATIVE_LOAD_H
#include "q2-panel-native-map.h"
#if defined(__HIPCC__) || defined(__CUDACC__)
#define LIE_Q2_LOAD_HD __host__ __device__
#else
#define LIE_Q2_LOAD_HD
#endif
typedef struct { uint32_t code, scales, dm; } lie_q2_panel_load_addresses;
/* Closed native target: 512 experts x 2560 rows x 3 physical Q2 blocks.
 * original_block < 3932160 and code_word < 16 are borrowed-source preconditions.
 * The entire 330301440-byte tensor fits u32. Factor the qualified permutation
 * by its original block/row coordinates, avoiding repeated wide division by
 * 63 and 21. Qualification compares every address against the existing map.
 * This transports original encoded fields; it performs no floating arithmetic. */
static inline LIE_Q2_LOAD_HD lie_q2_panel_load_addresses lie_q2_panel_load_make(
        uint32_t original_block, uint32_t code_word) {
    const uint32_t row=original_block/3u;
    const uint32_t sb=original_block%3u;
    const uint32_t base=(row&~127u)*252u+sb*10752u;
    const uint32_t local=row&127u;
    const lie_q2_panel_load_addresses out={
        base+(code_word/4u)*2048u+local*16u+(code_word%4u)*4u,
        base+8192u+local*16u,
        base+10240u+local*4u};
    return out;
}
#undef LIE_Q2_LOAD_HD
#endif
