/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q8_K_PLANAR_PROBE_H
#define LIE_QUALIFY_Q8_K_PLANAR_PROBE_H
#include "q8-k-planar-binding.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Qualification-only enqueue. Original source pack is the existing immutable
 * Q8 planar pack; this consumer never repacks or changes any encoded scale. */
int lie_qualify_q8_k_planar(const lie_q8_k_planar_binding *,
    const lie_qwen_dense_request *,const lie_qwen_q8_planar_plan *,void *stream);
#ifdef __cplusplus
}
#endif
#endif
