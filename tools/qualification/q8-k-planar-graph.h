/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q8_K_PLANAR_GRAPH_H
#define LIE_QUALIFY_Q8_K_PLANAR_GRAPH_H
#include "q8-k-planar-binding.h"
#include <string.h>

/* Qualification-only full explicit kernarg contract, independent of the
 * runtime graph-node enumeration. Both real consumers use64threads. */
typedef struct {
    const void *source;
    size_t source_bytes;
    lie_q8_k_planar_binding io;
    lie_qwen_dense_request request;
    lie_qwen_q8_planar_plan plan;
} lie_q8_k_planar_graph_binding;

static inline bool lie_q8_k_planar_graph_node(
    const lie_q8_k_planar_graph_binding *b,unsigned arm,
    void *const *arguments,size_t count,const uint32_t grid[3],
    const uint32_t block[3],size_t dynamic_lds) {
    lie_qwen_vector_plan route;
    if(!b||arm>1||!arguments||count!=(arm?4u:3u)||!grid||!block||dynamic_lds||
       !lie_q8_k_planar_bind(&b->io,&b->request,&b->plan,&route)||
       !b->source||b->source_bytes<b->plan.source_bytes||
       (uintptr_t)b->source%2||
       (uintptr_t)b->source>UINTPTR_MAX-b->source_bytes||
       !lie_q8_k_planar_disjoint(b->source,b->source_bytes,b->io.mirror,b->io.mirror_bytes)||
       !lie_q8_k_planar_disjoint(b->source,b->source_bytes,b->io.input,b->io.input_bytes)||
       !lie_q8_k_planar_disjoint(b->source,b->source_bytes,b->io.output,b->io.output_bytes)||
       grid[0]!=route.grid_x||grid[1]!=1||grid[2]!=1||
       block[0]!=64||block[1]!=1||block[2]!=1)return false;
    const uintptr_t expected[4]={arm?(uintptr_t)b->io.mirror:(uintptr_t)b->source,
        arm?(uintptr_t)b->io.mirror+b->plan.scales_offset:(uintptr_t)b->io.input,
        arm?(uintptr_t)b->io.input:(uintptr_t)b->io.output,(uintptr_t)b->io.output};
    for(size_t i=0;i<count;++i) {
        uintptr_t actual;
        if(!arguments[i])return false;
        memcpy(&actual,arguments[i],sizeof(actual));
        if(actual!=expected[i])return false;
    }
    return true;
}
#endif
