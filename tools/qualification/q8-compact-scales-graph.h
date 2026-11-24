/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q8_COMPACT_SCALES_GRAPH_H
#define LIE_QUALIFY_Q8_COMPACT_SCALES_GRAPH_H
#include "q8-compact-scales-binding.h"
static inline bool lie_q8_compact_scales_graph_node(
    const lie_q8_compact_scales_binding *b,const lie_qwen_dense_request *r,unsigned arm,
    void *const *arguments,size_t count,const uint32_t grid[3],
    const uint32_t block[3],size_t dynamic_lds) {
    /* Both arms use the original one-output/block64 geometry. The existing
     * native-arm checker validates every span and all three pointer values. */
    return arm<=1&&lie_q8_k_row_pairs_graph_node(b,r,0,arguments,count,grid,block,dynamic_lds);
}
#endif
