/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_HC_DOWN_UNROLL4_PROBE_H
#define LIE_QUALIFICATION_HC_DOWN_UNROLL4_PROBE_H
#include "lie/qwen_hc.h"
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_hc_down_unroll4(const lie_qwen_hc_down_chain_bindings *,
    unsigned variant, void *stream);
const void *lie_qualify_hc_down_unroll4_kernel(unsigned variant);
#ifdef __cplusplus
}
#endif
#endif
