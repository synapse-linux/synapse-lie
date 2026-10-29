/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q2_WEIGHT_PANEL_MAP_H
#define LIE_QUALIFY_Q2_WEIGHT_PANEL_MAP_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#if defined(__HIPCC__) || defined(__CUDACC__)
#define LIE_Q2_PANEL_HD __host__ __device__
#else
#define LIE_Q2_PANEL_HD
#endif
enum { LIE_Q2_PANEL_M=2560, LIE_Q2_PANEL_K=640,
       LIE_Q2_PANEL_ROW_BYTES=252, LIE_Q2_PANEL_EXPERT_BYTES=645120,
       LIE_Q2_PANEL_ROWS=128, LIE_Q2_PANEL_SB_BYTES=10752,
       LIE_Q2_PANEL_BYTES=32256 };
/* Permute all original bytes, including the unreached final K padding.
 * No coefficient, code, floating-point representation or byte count changes. */
static inline LIE_Q2_PANEL_HD size_t lie_q2_weight_panel_word(size_t source) {
    size_t row=source/63, in_row=source%63;
    size_t sb=in_row/21, word=in_row%21;
    size_t base=(row/128)*8064+sb*2688, local=row%128;
    if(word<4)return base+2048+local*4+word;
    if(word==20)return base+2560+local;
    word-=4;
    return base+(word/4)*512+local*4+word%4;
}
static inline LIE_Q2_PANEL_HD size_t lie_q2_weight_panel_base(unsigned row,unsigned kb) {
    return (size_t)(row/128)*32256+(size_t)(kb/8)*10752;
}
static inline LIE_Q2_PANEL_HD size_t lie_q2_weight_panel_code(unsigned row,unsigned kb,unsigned half) {
    return lie_q2_weight_panel_base(row,kb)+(size_t)((kb%8)/4)*4096+
           (row%128)*16+half*2048;
}
static inline LIE_Q2_PANEL_HD size_t lie_q2_weight_panel_scale(unsigned row,unsigned kb) {
    return lie_q2_weight_panel_base(row,kb)+8192+(row%128)*16+2*(kb%8);
}
static inline LIE_Q2_PANEL_HD size_t lie_q2_weight_panel_dm(unsigned row,unsigned kb) {
    return lie_q2_weight_panel_base(row,kb)+10240+(row%128)*4;
}
static inline bool lie_q2_weight_panel_extent(unsigned experts,size_t *bytes) {
    if(!bytes||!experts||experts>512)return false;
    *bytes=(size_t)experts*LIE_Q2_PANEL_EXPERT_BYTES;
    return true;
}
static inline bool lie_q2_weight_panel_pack_valid(const void *source,size_t source_bytes,
        const void *panel,size_t panel_bytes,unsigned experts) {
    size_t bytes=0;
    uintptr_t a=(uintptr_t)source,b=(uintptr_t)panel;
    if(!lie_q2_weight_panel_extent(experts,&bytes)||!a||!b||(a&3)||(b&3)||
       source_bytes<bytes||panel_bytes<bytes||a>UINTPTR_MAX-bytes||
       b>UINTPTR_MAX-bytes)return false;
    return a+bytes<=b||b+bytes<=a;
}
#undef LIE_Q2_PANEL_HD
#endif
