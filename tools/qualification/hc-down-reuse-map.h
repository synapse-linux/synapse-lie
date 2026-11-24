/* SPDX-License-Identifier: MIT */
#ifndef LIE_HC_DOWN_REUSE_MAP_H
#define LIE_HC_DOWN_REUSE_MAP_H
#include "hc-down-reuse-probe.h"
typedef struct {
 unsigned bm,bn,bk,wtm,wtn,grid_x,grid_y,threads,lds_bytes;
} lie_hcd_reuse_plan;
static inline bool lie_hcd_reuse_plan_make(
 const lie_qwen_hc_down_chain_bindings *b,unsigned variant,lie_hcd_reuse_plan *out) {
 lie_qwen_hc_down_chain_plan base;
 if(!out||variant>=LIE_HCD_VARIANTS||
    !lie_qwen_hc_down_fixed_surface_plan_make(b,&base))return false;
 const unsigned bm=variant==LIE_HCD_REUSE_160X64?160:64;
 const unsigned bn=variant==LIE_HCD_REUSE_160X64?64:32;
 const unsigned bk=variant==LIE_HCD_SELECTED?256:128;
 const unsigned wtm=variant==LIE_HCD_REUSE_160X64?80:16;
 const lie_hcd_reuse_plan p={bm,bn,bk,wtm,16,320/bm,2048/bn,base.threads,
                            (bm+bn)*(bk+8)*2};
 *out=p;return true;
}
#endif
