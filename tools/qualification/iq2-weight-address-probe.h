/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_IQ2_WEIGHT_ADDRESS_PROBE_H
#define LIE_QUALIFY_IQ2_WEIGHT_ADDRESS_PROBE_H
#include "lie/hip_qwen_routed.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Private numerical entries only. Original borrowed descriptor/allocation
 * ownership remains required; a checked integer offset does not prove it. */
bool lie_qualify_iq2_weight_global32(const lie_qwen_routed_request *,
    const lie_qwen_routed_bindings *,void *);
bool lie_qualify_iq2_weight_buffer32(const lie_qwen_routed_request *,
    const lie_qwen_routed_bindings *,void *);
#ifdef __cplusplus
}
#endif
#endif
