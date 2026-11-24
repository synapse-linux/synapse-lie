/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_Q8_AR_WEIGHT_ADDRESS_H
#define LIE_QUALIFICATION_Q8_AR_WEIGHT_ADDRESS_H
#include <stdbool.h>
#include <stdint.h>

#if defined(__HIPCC__)
#define LIE_Q8_AR_HD __host__ __device__ __forceinline__
#else
#define LIE_Q8_AR_HD inline
#endif

/* Only the existing C17 K2560/M16384-or13312, one-row/64-thread entry
 * may use this unchecked device expression. Weight scales/codes stay AoS. */
static LIE_Q8_AR_HD uint32_t lie_q8_ar_weight_block_offset(
    uint32_t row,uint32_t lane,uint32_t wave,uint32_t local_step) {
    const uint32_t block=lane/4+(wave+local_step*2)*8;
    return (row*80+block)*34;
}
#undef LIE_Q8_AR_HD

/* Independent checked envelope for the private coordinate qualification.
 * Refusal leaves the output unchanged. Code reads occupy [offset+2+4*kqs,+8). */
static inline bool lie_q8_ar_weight_offset(uint32_t m,uint32_t row,
    uint32_t thread,uint32_t local_step,uint32_t *out) {
    if(!out||(m!=16384&&m!=13312)||row>=m||thread>=64||local_step>=5)return false;
    const uint32_t lane=thread%32,wave=thread/32;
    const uint32_t block=lane/4+(wave+local_step*2)*8;
    const uint32_t offset=(row*80+block)*34;
    const uint32_t code_offset=offset+2+4*(2*(lane%4));
    if(offset>m*80*34-34||code_offset>m*80*34-8)return false;
    *out=offset;
    return true;
}
#endif
