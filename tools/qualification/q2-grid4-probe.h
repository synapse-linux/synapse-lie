/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q2_GRID4_PROBE_H
#define LIE_QUALIFY_Q2_GRID4_PROBE_H
#include "lie/hip_qwen_routed.h"
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_q2_grid4(const lie_qwen_routed_request *,
                         const lie_qwen_routed_bindings *, void *);
#ifdef __cplusplus
}
#endif
#endif
