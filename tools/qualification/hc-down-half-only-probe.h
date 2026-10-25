/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_DOWN_HALF_ONLY_PROBE_H
#define LIE_QUALIFY_HC_DOWN_HALF_ONLY_PROBE_H
#include "lie/qwen_hc.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Qualification-only. Same borrowed binding/geometry, but activated F32 is
 * deliberately not published and must remain unchanged. Half keeps every
 * original F32 rounding anchor. No production caller/default is registered. */
bool lie_qualify_hc_down_half_only(const lie_qwen_hc_down_chain_bindings *,void *);
#ifdef __cplusplus
}
#endif
#endif
