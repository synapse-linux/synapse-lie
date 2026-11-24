/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_DOWN_PANEL_PAIR_PROBE_H
#define LIE_QUALIFY_HC_DOWN_PANEL_PAIR_PROBE_H
#include "hc-down-panel-pair-map.h"
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_hc_down_panel_pair(const lie_qwen_hc_down_chain_bindings *,
                                    unsigned variant, void *stream);
const void *lie_qualify_hc_down_panel_pair_kernel(unsigned variant);
#ifdef __cplusplus
}
#endif
#endif
