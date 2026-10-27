/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_FIXED_SURFACE_GRAPH_H
#define LIE_QUALIFY_HC_FIXED_SURFACE_GRAPH_H
#include "hc-down-half-only-graph.h"

/* Function identity is checked before this ABI reader by the HIP inspector.
 * Both arms must bind the same2048-row shape; all pointers remain borrowed. */
static inline bool lie_hc_fixed_graph_node(
 const lie_qwen_hc_down_chain_bindings *b,void *const *args,size_t count,
 const uint32_t grid[3],const uint32_t block[3],size_t dynamic_lds,unsigned arm) {
 lie_qwen_hc_down_chain_plan p;
 if(arm>1||!lie_qwen_hc_down_fixed_surface_plan_make(b,&p))return false;
 if(arm==0)return lie_hc_down_graph_node(b,args,count,grid,block,dynamic_lds,32);
 if(!args||count!=4||!grid||!block||dynamic_lds||
    grid[0]!=p.grid_x||grid[1]!=p.grid_y||grid[2]!=1||
    block[0]!=p.threads||block[1]!=1||block[2]!=1)return false;
 const void *expected[4]={b->weights,b->input,b->activated,b->half};
 for(size_t i=0;i<4;++i) {
  const void *value;
  if(!args[i])return false;
  memcpy(&value,args[i],sizeof value);
  if(value!=expected[i])return false;
 }
 return true;
}
#endif
