/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q2_REUSE4_PROBE_H
#define LIE_QUALIFY_Q2_REUSE4_PROBE_H
#include "lie/hip_qwen_routed.h"
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_q2_reuse4(const lie_qwen_routed_request *,
                          const lie_qwen_routed_bindings *, void *);
#ifdef __cplusplus
}
#endif
#endif
