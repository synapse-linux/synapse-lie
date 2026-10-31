/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_DOWN_PACKED_GRAPH_H
#define LIE_QUALIFY_HC_DOWN_PACKED_GRAPH_H
#include "hc-down-fixed-surface-graph.h"
/* Caller verifies function identity before decoding the four-pointer ABI.
 * Validate the observed grid directly; never normalize a wrong launch grid. */
static inline bool lie_hcd_packed_graph_node(
 const lie_qwen_hc_down_chain_bindings *b,void *const *args,size_t count,
 const uint32_t grid[3],const uint32_t block[3],size_t dynamic_lds,unsigned variant) {
 lie_qwen_hc_down_chain_plan p;
 if(variant>2||!lie_qwen_hc_down_fixed_surface_plan_make(b,&p))return false;
 if(!args||count!=4||!grid||!block||dynamic_lds||
    grid[0]!=p.grid_x||grid[1]!=(variant==2?p.grid_y/2:p.grid_y)||grid[2]!=1||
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
