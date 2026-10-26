/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_MOE_FIXED_WIDTH_H
#define LIE_QUALIFY_HC_MOE_FIXED_WIDTH_H
#include "hc-moe-next-probe.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Synthetic qualification only; the normal model route remains unchanged. */
bool lie_qualify_hc_moe_fixed_width(const lie_hmn_binding *, bool candidate,
                                   void *stream);
const void *lie_qualify_hc_moe_fixed_width_kernel(bool candidate);
#ifdef __cplusplus
}
#endif
#endif
