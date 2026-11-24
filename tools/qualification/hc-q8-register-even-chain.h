/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_Q8_REGISTER_EVEN_CHAIN_H
#define LIE_QUALIFY_HC_Q8_REGISTER_EVEN_CHAIN_H
#include "hc-q8-register-even-probe.h"
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_hc_q8_register_even_chain(
    const lie_qwen_hqv_binding *, bool candidate, void *stream);
#ifdef __cplusplus
}
#endif
#endif
