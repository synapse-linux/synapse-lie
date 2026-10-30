/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_DOWN_BUFFER_GRAPH_H
#define LIE_QUALIFY_HC_DOWN_BUFFER_GRAPH_H
#include "hc-down-fixed-surface-graph.h"
/* Both functions have the existing checked four-pointer fixed-surface ABI.
 * Function identity is independently checked before any argument is read. */
static inline bool lie_hcd_buffer_graph_node(
    const lie_qwen_hc_down_chain_bindings *b,void *const *args,size_t count,
    const uint32_t grid[3],const uint32_t block[3],size_t lds,unsigned arm){
    return arm<=1&&lie_hc_fixed_graph_node(b,args,count,grid,block,lds,1);
}
#endif
