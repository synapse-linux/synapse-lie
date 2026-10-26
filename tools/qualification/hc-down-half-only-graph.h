/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_DOWN_HALF_ONLY_GRAPH_H
#define LIE_QUALIFY_HC_DOWN_HALF_ONLY_GRAPH_H
#include "lie/qwen_hc.h"
#include <string.h>

/* Qualification-only: every explicit byte of the real ten-argument ABI.
 * This checks the borrowed binding, not ownership or performance admission. */
static inline bool lie_hc_down_graph_node(
 const lie_qwen_hc_down_chain_bindings *b,void *const *args,size_t count,
 const uint32_t grid[3],const uint32_t block[3],size_t dynamic_lds,
 uint32_t token_tile) {
 lie_qwen_hc_down_chain_plan p;
 if((token_tile!=32&&token_tile!=64)||!b||!args||count!=10||!grid||!block||dynamic_lds||
    !lie_qwen_hc_down_chain_plan_make(b,&p)||
    grid[0]!=p.grid_x||grid[1]!=(b->rows+token_tile-1)/token_tile||grid[2]!=1||
    block[0]!=p.threads||block[1]!=1||block[2]!=1)return false;
 const void *ptrs[4]={b->weights,b->input,b->activated,b->half};
 const size_t slots[4]={0,1,2,8};
 for(size_t i=0;i<4;++i) {
  const void *actual;
  if(!args[slots[i]])return false;
  memcpy(&actual,args[slots[i]],sizeof(actual));
  if(actual!=ptrs[i])return false;
 }
 const int expected[5]={320,10240,(int)b->rows,10240,10240};
 for(size_t i=0;i<5;++i) {
  int actual;
  if(!args[i+3])return false;
  memcpy(&actual,args[i+3],sizeof(actual));
  if(actual!=expected[i])return false;
 }
 float scale;
 if(!args[9])return false;
 memcpy(&scale,args[9],sizeof(scale));
 return !memcmp(&scale,&p.scale,sizeof(scale));
}
/* Preserve the existing 32-token half-only fixture contract. */
static inline bool lie_hc_half_graph_node(
 const lie_qwen_hc_down_chain_bindings *b,void *const *args,size_t count,
 const uint32_t grid[3],const uint32_t block[3],size_t dynamic_lds) {
 return lie_hc_down_graph_node(b,args,count,grid,block,dynamic_lds,32);
}
#endif
