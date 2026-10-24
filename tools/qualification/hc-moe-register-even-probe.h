/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_MOE_REGISTER_EVEN_H
#define LIE_QUALIFY_HC_MOE_REGISTER_EVEN_H
#include "hc-moe-next-probe.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Private numerical fixture only. There is no model selector for this variant. */
bool lie_qualify_hc_moe_register_even(const lie_hmn_binding *, bool candidate,
                                    void *stream);
const void *lie_qualify_hc_moe_register_even_kernel(bool candidate);
#ifdef __cplusplus
}
#endif
#endif
