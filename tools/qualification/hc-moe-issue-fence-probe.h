/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_MOE_ISSUE_FENCE_H
#define LIE_QUALIFY_HC_MOE_ISSUE_FENCE_H
#include "hc-moe-next-probe.h"
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_hc_moe_issue_fence(const lie_hmn_binding*,bool,void*);
const void* lie_qualify_hc_moe_issue_fence_kernel(bool);
#ifdef __cplusplus
}
#endif
#endif
