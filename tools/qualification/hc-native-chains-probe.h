/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_NATIVE_CHAINS_H
#define LIE_QUALIFY_HC_NATIVE_CHAINS_H
#include "hc-deferred-surface-graph.h"
enum { LIE_HNC_NATIVE, LIE_HNC_ROW16, LIE_HNC_ROW8, LIE_HNC_ROW4, LIE_HNC_ARMS };
/* Same native grid, block and full11ABI in every arm. No geometry adapter. */
static inline bool lie_hnc_graph_node(const lie_qwen_hmp_binding *b,unsigned arm,
    const void *const *args,size_t nargs,const uint32_t grid[3],
    const uint32_t block[3],size_t dynamic_lds) {
  return arm<LIE_HNC_ARMS &&
         lie_hds_graph_node(b,false,args,nargs,grid,block,dynamic_lds);
}
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_hc_native_chains(const lie_qwen_hmp_binding *,unsigned,void *);
void *lie_qualify_hc_native_chains_function(unsigned);
#ifdef __cplusplus
}
#endif
#endif
