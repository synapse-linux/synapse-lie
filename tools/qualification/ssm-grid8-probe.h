// SPDX-License-Identifier: MIT
#ifndef LIE_QUALIFICATION_SSM_GRID8_PROBE_H
#define LIE_QUALIFICATION_SSM_GRID8_PROBE_H
#include "ssm-grid8-map.h"
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Private exact2048-row qualification; borrowed original Q8/F16/F32 inputs.
 * No allocation,stream wait,model selection or alternate-path retry. */
bool lie_qualify_ssm_grid8(const void *,const void *,const float *,
    const float *,float *,float *,uint32_t,uint32_t,uint32_t,uint32_t,
    uint32_t,void *);
#ifdef __cplusplus
}
#endif
#endif
