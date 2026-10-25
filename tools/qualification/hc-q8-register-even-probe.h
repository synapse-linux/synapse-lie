/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_Q8_REGISTER_EVEN_H
#define LIE_QUALIFY_HC_Q8_REGISTER_EVEN_H
#include "lie/qwen_hc_q8_norm_view.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Private producer-only qualification; unchanged borrowed-span descriptor.
 * Hidden2560/four streams/three injection parts are enforced by its C17 owner.
 * No allocation, synchronization or model selector is introduced. */
bool lie_qualify_hc_q8_register_even_produce(
    const lie_qwen_hqv_binding *, bool candidate, float eps, void *stream);
const void *lie_qualify_hc_q8_register_even_function(bool candidate);
#ifdef __cplusplus
}
#endif
#endif
