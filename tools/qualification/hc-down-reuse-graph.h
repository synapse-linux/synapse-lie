/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HCD_REUSE_GRAPH_H
#define LIE_QUALIFY_HCD_REUSE_GRAPH_H
#include "hc-down-reuse-map.h"
#include <string.h>
#if !defined(LIE_HCD_CONTROL) || !defined(LIE_HCD_CANDIDATE)
#error "Freeze the HC reuse comparison roles"
#endif
static inline bool lie_hcd_reuse_graph_node(
 const lie_qwen_hc_down_chain_bindings *b,void *const *args,size_t count,
 const uint32_t grid[3],const uint32_t block[3],size_t lds,unsigned arm) {
 lie_hcd_reuse_plan p;
 if(arm>1||!lie_hcd_reuse_plan_make(b,arm?LIE_HCD_CANDIDATE:LIE_HCD_CONTROL,&p)||
    !args||count!=4||!grid||!block||lds||grid[0]!=p.grid_x||grid[1]!=p.grid_y||
    grid[2]!=1||block[0]!=p.threads||block[1]!=1||block[2]!=1)return false;
 const void *expected[]={b->weights,b->input,b->activated,b->half};
 for(unsigned i=0;i<4;++i){
  const void* actual;
  if(!args[i])return false;
  memcpy(&actual,args[i],sizeof actual);
  if(actual!=expected[i])return false;
 }
 return true;
}
#endif
