/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_NEXT_WEIGHTS_H
#define LIE_QUALIFY_HC_NEXT_WEIGHTS_H
#include "hc-moe-next-probe.h"
#include "hc-next-weights-address.h"
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_hc_moe_next_weights(const lie_hmn_binding *, bool, void *);
const void *lie_qualify_hc_moe_next_weights_kernel(bool);
#ifdef __cplusplus
}
#endif
#endif
