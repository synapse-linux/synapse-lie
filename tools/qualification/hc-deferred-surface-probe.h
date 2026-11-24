/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_HC_DEFERRED_SURFACE_H
#define LIE_QUALIFICATION_HC_DEFERRED_SURFACE_H
#include "lie/qwen_hc_mix_parallel.h"
/* Private original-prefill surface, not a production selector. Both arms use
 * the same strict borrowed spans. No allocation or fallback after enqueue. */
static inline bool lie_hc_deferred_surface_valid(const lie_qwen_hmp_binding *b) {
  return b && b->rows == 2048 && b->deferred && !b->q8 &&
         lie_qwen_hmp_valid(b);
}
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_hc_deferred_surface(const lie_qwen_hmp_binding *, bool candidate,
                                   void *stream);
void *lie_qualify_hc_deferred_function(bool candidate);
#ifdef __cplusplus
}
#endif
#endif
