/* SPDX-License-Identifier: MIT */
/* Compile actual hinted readers separately from the synthetic producer. */
#include "q8-weight-cache-hint-loads.h"
#ifdef __cplusplus
extern "C" {
#endif
uint16_t lie_qualify_q8_hint_scale_read(const void *p) {
    return lie_q8_hint_scale_bits(p);
}
uint32_t lie_qualify_q8_hint_word_read(const void *p,unsigned word) {
    return lie_q8_hint_word_bits(p,word);
}
#ifdef __cplusplus
}
#endif
