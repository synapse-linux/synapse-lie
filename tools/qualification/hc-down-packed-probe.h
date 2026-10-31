// SPDX-License-Identifier: MIT
#ifndef LIE_QUALIFY_HC_DOWN_PACKED_PROBE_H
#define LIE_QUALIFY_HC_DOWN_PACKED_PROBE_H
#include "lie/qwen_hc.h"
#ifdef __cplusplus
extern "C" {
#endif
// 0: exact selected padded64x32; 1: packed64x32; 2: packed64x64.
bool lie_qualify_hc_down_packed(
    const lie_qwen_hc_down_chain_bindings *bindings, unsigned variant, void *stream);
const void *lie_qualify_hc_down_packed_kernel(unsigned variant);
#ifdef __cplusplus
}
#endif
#endif
