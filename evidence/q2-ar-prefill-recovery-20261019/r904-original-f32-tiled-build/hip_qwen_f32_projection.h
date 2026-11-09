/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_F32_PROJECTION_H
#define LIE_HIP_QWEN_F32_PROJECTION_H
#include "lie/qwen_f32_projection.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Qualification-only gfx1151 entry. F32 weights, activations, products and
 * accumulation; no packing, narrowing, allocation or host synchronization.
 * False after enqueue is sticky and must never trigger a fallback retry. */
bool lie_hip_qwen_f32_stack_tiled(const lie_qwen_f32_projection_binding *,void *stream);
#ifdef __cplusplus
}
#endif
#endif
