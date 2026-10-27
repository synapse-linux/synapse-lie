/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SSM_SMALL_TILE_PROBE_H
#define LIE_QUALIFICATION_SSM_SMALL_TILE_PROBE_H
#include "ssm-probe-binding.h"

/* Private geometry only. A BK2 control separates tile size from BK4 staging.
 * No allocation, enqueue, format change or normal model selection here. */
static inline bool lie_qualify_ssm_small_tile_plan(
    unsigned k_blocks, const void *weights, const void *input,
    const void *conv, const void *history, const void *qkv,
    const void *convolved, uint32_t n, uint32_t m, uint32_t k,
    uint32_t channels, uint32_t taps, lie_qwen_f16_projection_plan *out) {
    lie_qwen_f16_projection_plan p;
    if (!out || (k_blocks!=2 && k_blocks!=4) ||
        !lie_qualify_ssm_binding_plan(weights,input,conv,history,qkv,convolved,
                                    n,m,k,channels,taps,&p)) return false;
    p.grid_x=n/64+(n%64!=0);
    p.grid_y=m/128;
    *out=p;
    return true;
}

#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_ssm_small_tile_bk2(const void*,const void*,const float*,
    const float*,float*,float*,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,void*);
bool lie_qualify_ssm_small_tile_bk4(const void*,const void*,const float*,
    const float*,float*,float*,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,void*);
#ifdef __cplusplus
}
#endif
#endif
