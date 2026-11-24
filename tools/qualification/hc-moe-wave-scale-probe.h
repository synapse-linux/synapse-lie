/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_MOE_WAVE_SCALE_H
#define LIE_QUALIFY_HC_MOE_WAVE_SCALE_H
#include "hc-moe-next-probe.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Private numerical fixture only. There is no model selector for this variant. */
bool lie_qualify_hc_moe_wave_scale(const lie_hmn_binding *, bool candidate,
                                    void *stream);
const void *lie_qualify_hc_moe_wave_scale_kernel(bool candidate);
#ifdef __cplusplus
}
#endif
#endif
