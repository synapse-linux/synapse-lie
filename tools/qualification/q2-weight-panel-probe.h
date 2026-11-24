/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q2_WEIGHT_PANEL_PROBE_H
#define LIE_QUALIFY_Q2_WEIGHT_PANEL_PROBE_H
#include "lie/hip_qwen_routed.h"
#include "q2-weight-panel-map.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Explicit private mirror. The owner must complete pack before any consumer;
 * this API neither allocates nor publishes model/cache state. */
bool lie_qualify_q2_weight_panel_pack(const void *,size_t,void *,size_t,unsigned,void *);
bool lie_qualify_q2_weight_panel(const lie_qwen_routed_request *,
    const lie_qwen_routed_bindings *,const void *,size_t,void *);
#ifdef __cplusplus
}
#endif
#endif
