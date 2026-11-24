/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SSM_LDS_COLOUR_PROBE_H
#define LIE_QUALIFICATION_SSM_LDS_COLOUR_PROBE_H
#include "ssm-probe-graph.h"
#include "ssm-q8-address.h"
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_ssm_lds_colour(const void *,const void *,const float *,const float *,
    float *,float *,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,void *);
#ifdef __cplusplus
}
#endif
#endif
