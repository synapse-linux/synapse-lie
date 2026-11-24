/* SPDX-License-Identifier: MIT */
#ifndef LIE_HC_DOWN_REUSE_PROBE_H
#define LIE_HC_DOWN_REUSE_PROBE_H
#include "lie/qwen_hc.h"
#ifdef __cplusplus
extern "C" {
#endif
enum { LIE_HCD_SELECTED, LIE_HCD_MATCHED_BK128, LIE_HCD_REUSE_160X64,
       LIE_HCD_VARIANTS };
/* Qualification only. Original F16/F32 outputs and fixed2048-row envelope. */
bool lie_qualify_hc_down_reuse(const lie_qwen_hc_down_chain_bindings *,
                             unsigned variant,void *stream);
const void *lie_qualify_hc_down_reuse_kernel(unsigned variant);
#ifdef __cplusplus
}
#endif
#endif
