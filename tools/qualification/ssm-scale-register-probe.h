/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SSM_SCALE_REGISTER_PROBE_H
#define LIE_QUALIFICATION_SSM_SCALE_REGISTER_PROBE_H
#include "ssm-probe-binding.h"

/* The shared native binding owns all validation and geometry. Only the
 * private compile-time K-stage width differs; no allocation or enqueue here. */
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_ssm_scale_register_bk2(const void*,const void*,const float*,
    const float*,float*,float*,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,void*);
bool lie_qualify_ssm_scale_register_bk4(const void*,const void*,const float*,
    const float*,float*,float*,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,void*);
bool lie_qualify_ssm_compact_scale_lds(const void*,const void*,const float*,
    const float*,float*,float*,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,void*);
#ifdef __cplusplus
}
#endif
#endif
