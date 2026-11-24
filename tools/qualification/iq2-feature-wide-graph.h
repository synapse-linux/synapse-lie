/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_IQ2_FEATURE_WIDE_GRAPH_H
#define LIE_QUALIFY_IQ2_FEATURE_WIDE_GRAPH_H
#include "iq2-feature-wide-probe.h"
#include <string.h>
/* Actual HIP graph node contract. No device dereference or buffer ownership. */
static inline bool lie_iq2_feature_graph_node(const lie_qwen_routed_request *r,
    const lie_qwen_routed_bindings *b,bool candidate,void *const *arguments,
    size_t count,const uint32_t grid[3],const uint32_t block[3],size_t dynamic_lds) {
    lie_qwen_routed_plan p;
    if(!r || !b || !arguments || count!=12 || !grid || !block || dynamic_lds ||
       !(candidate?lie_iq2_feature_wide_plan(r,b,&p):
         (lie_qwen_routed_plan_make(r,&p) && p.fixed_iq2_bounds &&
          lie_qwen_routed_bindings_valid(r,b))) ||
       grid[0]!=p.grid.x || grid[1]!=p.grid.y || grid[2]!=p.grid.z ||
       block[0]!=256 || block[1]!=1 || block[2]!=1)return false;
    const uintptr_t expected[12]={(uintptr_t)b->weights,(uintptr_t)b->input,
        (uintptr_t)b->tiles,(uintptr_t)b->bounds,(uintptr_t)b->rows_in,
        (uintptr_t)b->rows_out,0,(uintptr_t)b->output,0,
        (uintptr_t)r->m,(uintptr_t)r->k,(uintptr_t)b->up};
    for(size_t i=0;i<count;++i) {
        uintptr_t value;
        if(!arguments[i])return false;
        memcpy(&value,arguments[i],sizeof(value));
        if(value!=expected[i])return false;
    }
    return true;
}
#endif
