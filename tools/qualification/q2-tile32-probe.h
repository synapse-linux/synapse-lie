/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_Q2_TILE32_PROBE_H
#define LIE_QUALIFICATION_Q2_TILE32_PROBE_H
#include "lie/qwen_routed.h"
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_q2_tile32(const lie_qwen_routed_request *,
                          const lie_qwen_routed_bindings *, void *);
#ifdef __cplusplus
}
#endif
#endif
