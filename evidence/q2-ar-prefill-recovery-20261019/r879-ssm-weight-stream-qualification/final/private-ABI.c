/* SPDX-License-Identifier: MIT */
#include "ssm-weight-stream-probe.h"
typedef bool (*expected_type)(const void *,const void *,const float *,const float *,
    float *,float *,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,void *);
_Static_assert(_Generic(&lie_qualify_ssm_weight_stream,expected_type:1,default:0),
    "Private qualifier's complete C17 ABI differs");
