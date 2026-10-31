/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_SSM_GROUP8_MODEL_H
#define LIE_HIP_QWEN_SSM_GROUP8_MODEL_H
#include "lie/hip_qwen_f16_projection.h"
#if !defined(LIE_QWEN_SSM_GROUP8_MODEL_SCREEN) || !LIE_QWEN_SSM_GROUP8_MODEL_SCREEN
#error "SSM group8 model submission is private qualification only"
#endif
#ifdef __cplusplus
extern "C" {
#endif
/* Original native ABI and borrowed device objects. Only the retained host
 * symbol is renamed; the original GPU image and host instructions stay exact. */
bool lie_hip_qwen_f16_ssm_variant_retained(bool, const void *, const void *,
    const float *, const float *, float *, float *, uint32_t, uint32_t,
    uint32_t, uint32_t, uint32_t, void *);
bool lie_qualify_ssm_grid8(const void *, const void *, const float *,
    const float *, float *, float *, uint32_t, uint32_t, uint32_t,
    uint32_t, uint32_t, void *);
bool lie_hip_qwen_ssm_group8_resident(void);
/* Alias of the exact saved HIP kernel handle object, not its device stub or
 * another declaration/module. Object binding verifies its type/size/relocation.
 * HIP lookup uses this object's ADDRESS; its contents point at the launch
 * stub and must not be used as the function key. Neither reads model data. */
extern const void *const lie_ssm_group8_host_handle;
#ifdef __cplusplus
}
#endif
#endif
