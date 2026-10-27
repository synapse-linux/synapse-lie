/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_CALIBRATION_POLICY_H
#define LIE_QUALIFY_HC_CALIBRATION_POLICY_H
#include "hc-graph-comparison.h"
#include <stddef.h>
#include <stdint.h>

enum {LIE_HC_CALIBRATION_EPOCHS=14,LIE_HC_CALIBRATION_CELLS=4,
 LIE_HC_CALIBRATION_BANKS=3,LIE_HC_CALIBRATION_ROWS=2048,
 LIE_HC_CALIBRATION_K=10240,LIE_HC_CALIBRATION_M=320,
 LIE_HC_CALIBRATION_GUARD=16};
typedef struct {
 unsigned epoch,slot,cell,first,timed_graph_replays,prewarm_graph_replays;
 unsigned idle_ms;
 bool warmup,private_candidate;
 lie_hc_graph_comparison comparison;
} lie_hc_calibration_case;

static inline bool lie_hc_calibration_case_make(unsigned epoch,unsigned slot,
 lie_hc_calibration_case *out) {
 if(!out||epoch>=LIE_HC_CALIBRATION_EPOCHS||slot>=LIE_HC_CALIBRATION_CELLS)return false;
 const unsigned cell=(epoch+slot)%LIE_HC_CALIBRATION_CELLS;
 const lie_hc_calibration_case p={epoch,slot,cell,epoch%2,16,
  (cell&2u)?64u:0u,500,epoch<2,(cell&1u)!=0,
  (cell&1u)?LIE_HC_GRAPH_DISTINCT_VARIANTS:LIE_HC_GRAPH_IDENTICAL_CONTROL};
 *out=p;return true;
}

static inline uint32_t lie_hc_calibration_rng(uint32_t *state) {
 uint32_t x=*state;x^=x<<13;x^=x>>17;x^=x<<5;*state=x;return x;
}
/* Exact retained R456 timing-bank initializer, including its guard words.
 * Its independent reference is the already captured full original bank. */
static inline bool lie_hc_calibration_fill(uint16_t *w,size_t wn,
 uint16_t *x,size_t xn,unsigned bank) {
 if(!w||!x||bank>=LIE_HC_CALIBRATION_BANKS||
    wn!=(size_t)LIE_HC_CALIBRATION_M*LIE_HC_CALIBRATION_K+2*LIE_HC_CALIBRATION_GUARD||
    xn!=(size_t)LIE_HC_CALIBRATION_ROWS*LIE_HC_CALIBRATION_K+2*LIE_HC_CALIBRATION_GUARD)return false;
 uint32_t seed=UINT32_C(0x17627d3)+(bank+37u)*317u;
 for(unsigned a=0;a<2;++a) {
  uint16_t *values=a?x:w;const size_t count=a?xn:wn;
  for(size_t i=0;i<count;++i) {
   uint32_t q=lie_hc_calibration_rng(&seed);
   values[i]=(uint16_t)((q&UINT32_C(0x8000))|((7u+q%8u)<<10)|(q&1023u));
  }
 }
 return true;
}
#endif
