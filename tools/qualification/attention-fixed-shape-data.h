/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_ATTENTION_FIXED_SHAPE_DATA_H
#define LIE_QUALIFY_ATTENTION_FIXED_SHAPE_DATA_H
#include "attention-fixed-shape-binding.h"

/* Synthetic data only. These functions cannot read an original model: all
 * values are derived from a bank/row/token index, not supplied weight arrays.
 * Scale = signed2^(-13+s), s=0..3; input = a/64, a=-5..5. Therefore
 * every raw dot product is integer/2^19 with sum(abs(integer products)) <=
 * 2560*128*5*8 = 13107200 < 2^24. Each F16 operand/product and every scalar
 * IEEE F32 partial sum is exact. This does not specify WMMA's internal
 * accumulation: R475 reproduces native WMMA deviations on these operands.
 * Native/private bit parity and mathematical errors are separate checks. */
static inline uint32_t lie_aq_mix(uint32_t x) {
    x ^= x >> 16; x *= UINT32_C(0x7feb352d);
    x ^= x >> 15; x *= UINT32_C(0x846ca68b);
    return x ^ (x >> 16);
}
static inline int lie_aq_code(unsigned bank, unsigned row, unsigned k) {
    return (int)(lie_aq_mix(UINT32_C(0x12598abc) ^
        bank*UINT32_C(0x97c29b3d) ^ row*UINT32_C(0x41c64e6d) ^ k) & 255u)-128;
}
static inline uint32_t lie_aq_scale_key(unsigned bank, unsigned row,
                                        unsigned block) {
    return lie_aq_mix(UINT32_C(0xa9751e3b) ^ bank*UINT32_C(0x85ebca6b) ^
        row*UINT32_C(0xc2b2ae35) ^ block);
}
static inline uint16_t lie_aq_scale_word(unsigned bank, unsigned row,
                                         unsigned block) {
    const uint32_t x = lie_aq_scale_key(bank,row,block);
    return x%13u == 0 ? 0 : (uint16_t)(((2u+(x&3u))<<10) |
                                      ((x&16u) ? 0x8000u : 0));
}
static inline int lie_aq_input_integer(unsigned bank, unsigned token,
                                        unsigned k) {
    return (int)(lie_aq_mix(UINT32_C(0xf631a4b9) ^
        bank*UINT32_C(0x9e3779b9) ^ token*UINT32_C(0x27d4eb2d) ^ k)%11u)-5;
}
static inline uint16_t lie_aq_input_word(unsigned bank, unsigned token,
                                          unsigned k) {
    const int a = lie_aq_input_integer(bank,token,k);
    if (!a) return 0;
    const unsigned u = (unsigned)(a<0 ? -a : a);
    const unsigned power = u>=4 ? 2 : u>=2 ? 1 : 0;
    return (uint16_t)(((9u+power)<<10) | ((u-(1u<<power))<<(10-power)) |
                      (a<0 ? 0x8000u : 0));
}
static inline bool lie_aq_fill_weights(uint8_t *out, size_t bytes,
                                        unsigned bank) {
    const size_t required = (size_t)LIE_AQ_M*(LIE_AQ_K/32)*34;
    if (!out || bytes != required || bank>=3) return false;
    for (unsigned row=0; row<LIE_AQ_M; ++row)
        for (unsigned block=0; block<LIE_AQ_K/32; ++block) {
            uint8_t *p = out + ((size_t)row*(LIE_AQ_K/32)+block)*34;
            const uint16_t scale = lie_aq_scale_word(bank,row,block);
            p[0]=(uint8_t)scale; p[1]=(uint8_t)(scale>>8);
            for (unsigned c=0; c<32; ++c)
                p[2+c]=(uint8_t)lie_aq_code(bank,row,block*32+c);
        }
    return true;
}
static inline bool lie_aq_fill_input(uint16_t *out, size_t words,
                                       unsigned rows, unsigned bank) {
    if (!out || !rows || rows>LIE_AQ_MAX_ROWS || bank>=3 ||
        words != (size_t)rows*LIE_AQ_K) return false;
    for (unsigned token=0; token<rows; ++token)
        for (unsigned k=0; k<LIE_AQ_K; ++k)
            out[(size_t)token*LIE_AQ_K+k]=lie_aq_input_word(bank,token,k);
    return true;
}
static inline bool lie_aq_raw_numerator(unsigned weight_bank,
    unsigned input_bank, unsigned row, unsigned token, int32_t *out) {
    if (!out || weight_bank>=3 || input_bank>=3 || row>=LIE_AQ_M ||
        token>=LIE_AQ_MAX_ROWS) return false;
    int32_t sum=0;
    for (unsigned block=0; block<LIE_AQ_K/32; ++block) {
        const uint32_t key=lie_aq_scale_key(weight_bank,row,block);
        if (key%13u==0) continue;
        const int factor=(key&16u ? -1 : 1)*(int)(1u<<(key&3u));
        for (unsigned c=0; c<32; ++c) {
            const unsigned k=block*32+c;
            sum+=lie_aq_code(weight_bank,row,k)*
                 lie_aq_input_integer(input_bank,token,k)*factor;
        }
    }
    *out=sum; return true;
}
static inline float lie_aq_gamma(unsigned bank, unsigned col, bool key) {
    const unsigned x=lie_aq_mix(bank*97u+col*19u+(key?31u:7u));
    const int value=(key?64:96)+(int)(x%63u)-31;
    return (col%37u==0 ? 0.0f : (x&128u ? -1.0f : 1.0f)*value/64.0f);
}
static inline float lie_aq_frequency(unsigned bank, unsigned pair) {
    return (float)((pair+13u*bank)%32u+1u)/2048.0f;
}
#endif
