/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SSM_STAGE32_PROBE_H
#define LIE_QUALIFICATION_SSM_STAGE32_PROBE_H
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_ssm_stage32(const void *, const void *, const float *, const float *,
    float *, float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void *);
#ifdef __cplusplus
}
#endif
#endif
