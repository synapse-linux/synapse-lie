/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SSM_PREFETCH_FENCE_PROBE_H
#define LIE_QUALIFICATION_SSM_PREFETCH_FENCE_PROBE_H
#include "ssm-probe-binding.h"
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_ssm_prefetch_fenced(const void *, const void *, const float *,
    const float *, float *, float *, uint32_t, uint32_t, uint32_t, uint32_t,
    uint32_t, void *);
bool lie_qualify_ssm_prefetch_unfenced(const void *, const void *, const float *,
    const float *, float *, float *, uint32_t, uint32_t, uint32_t, uint32_t,
    uint32_t, void *);
#ifdef __cplusplus
}
#endif
#endif
