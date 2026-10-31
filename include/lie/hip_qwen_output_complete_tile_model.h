/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_OUTPUT_COMPLETE_TILE_MODEL_H
#define LIE_HIP_QWEN_OUTPUT_COMPLETE_TILE_MODEL_H
#include "lie/hip_qwen_f16_projection.h"
#if !defined(LIE_QWEN_OUTPUT_COMPLETE_TILE_MODEL_SCREEN) || !LIE_QWEN_OUTPUT_COMPLETE_TILE_MODEL_SCREEN
#error "Complete-tile output model submission is private qualification only"
#endif
#ifdef __cplusplus
extern "C" {
#endif
/* Same native ABI, renamed on the retained host object only. All buffers and
 * the stream are borrowed. C17 owns exact-shape selection and sticky failures;
 * the numerical object is the exact R682 object GPU-qualified by R683. */
bool lie_hip_qwen_dense_f16_retained(const void *, const void *, float *,
    size_t, size_t, size_t, void *);
bool lie_hip_qwen_output_complete_tile_resident(void);
bool lie_qualify_output_fixed(const void *, const void *, float *,
    uint32_t, uint32_t, uint32_t, unsigned, void *);
const void *lie_qualify_output_fixed_kernel(unsigned);
#ifdef __cplusplus
}
#endif
#endif
