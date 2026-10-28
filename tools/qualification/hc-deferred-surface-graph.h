/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_DEFERRED_SURFACE_GRAPH_H
#define LIE_QUALIFY_HC_DEFERRED_SURFACE_GRAPH_H
#include "hc-deferred-surface-probe.h"
#include <string.h>
/* All argument cells are host-owned HIP capture metadata. GPU addresses are
 * compared as opaque integers, never dereferenced by this C17 checker. */
static inline bool lie_hds_graph_node(const lie_qwen_hmp_binding *b,bool candidate,
    const void *const *args,size_t nargs,const uint32_t grid[3],
    const uint32_t block[3],size_t dynamic_lds) {
  if(!lie_hc_deferred_surface_valid(b)||sizeof(uintptr_t)!=8||sizeof(size_t)!=8||
      !args||!grid||!block||dynamic_lds||nargs!=(candidate?7u:11u)||
      grid[0]!=16||grid[1]!=40||grid[2]!=1||
      block[0]!=512||block[1]!=1||block[2]!=1)return false;
  uintptr_t expected[11]={(uintptr_t)b->span[LIE_QWEN_HMP_UP].data,
    (uintptr_t)b->span[LIE_QWEN_HMP_LOW].data,(uintptr_t)b->span[LIE_QWEN_HMP_MIX].data};
  if(candidate) {
    expected[3]=(uintptr_t)b->span[LIE_QWEN_HMP_NORM].data;
    expected[4]=(uintptr_t)b->span[LIE_QWEN_HMP_HALF].data;
    expected[5]=(uintptr_t)b->span[LIE_QWEN_HMP_SCALES].data;
    expected[6]=(uintptr_t)b->span[LIE_QWEN_HMP_GAMMA].data;
  } else {
    expected[3]=2048;expected[4]=10240;expected[5]=320;
    expected[6]=(uintptr_t)b->span[LIE_QWEN_HMP_NORM].data;
    expected[7]=(uintptr_t)b->span[LIE_QWEN_HMP_HALF].data;
    expected[8]=0;
    expected[9]=(uintptr_t)b->span[LIE_QWEN_HMP_SCALES].data;
    expected[10]=(uintptr_t)b->span[LIE_QWEN_HMP_GAMMA].data;
  }
  for(size_t i=0;i<nargs;++i) {
    uintptr_t actual=0;
    if(!args[i])return false;
    memcpy(&actual,args[i],sizeof(actual));
    if(actual!=expected[i])return false;
  }
  return true;
}
#endif
