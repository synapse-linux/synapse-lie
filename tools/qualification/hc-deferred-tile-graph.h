/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_DEFERRED_TILE_GRAPH_H
#define LIE_QUALIFY_HC_DEFERRED_TILE_GRAPH_H
#include "hc-deferred-surface-graph.h"
/* The original full11argument check is shared;only the already-checked
 * grid is normalized before reuse. No seven-argument variant is accepted. */
static inline bool lie_hdt_graph_node(const lie_qwen_hmp_binding *b,bool candidate,
    const void *const *args,size_t nargs,const uint32_t grid[3],
    const uint32_t block[3],size_t dynamic_lds) {
  if(!grid||grid[0]!=16||grid[1]!=(candidate?80u:40u)||grid[2]!=1)return false;
  const uint32_t native_grid[3]={16,40,1};
  return lie_hds_graph_node(b,false,args,nargs,native_grid,block,dynamic_lds);
}
#endif
