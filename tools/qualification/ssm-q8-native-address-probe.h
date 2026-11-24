/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SSM_Q8_NATIVE_ADDRESS_PROBE_H
#define LIE_QUALIFICATION_SSM_Q8_NATIVE_ADDRESS_PROBE_H
#include "ssm-probe-binding.h"
#include "ssm-q8-address.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_SSM_Q8_ADDRESS_DECLARE(name) \
bool name(const void *,const void *,const float *,const float *,float *,float *, \
    uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,void *)
LIE_SSM_Q8_ADDRESS_DECLARE(lie_qualify_ssm_q8_native64);
LIE_SSM_Q8_ADDRESS_DECLARE(lie_qualify_ssm_q8_global32);
LIE_SSM_Q8_ADDRESS_DECLARE(lie_qualify_ssm_q8_buffer32);
#undef LIE_SSM_Q8_ADDRESS_DECLARE
#ifdef __cplusplus
}
#endif
#endif
