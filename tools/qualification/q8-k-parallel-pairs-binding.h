/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q8_K_PARALLEL_PAIRS_BINDING_H
#define LIE_QUALIFY_Q8_K_PARALLEL_PAIRS_BINDING_H
#include "q8-k-row-pairs-binding.h"
typedef lie_q8_k_row_pairs_binding lie_q8_k_parallel_pairs_binding;
/* Reuse the exact original shape/format/span admission; only private CTA
 * ownership changes. Model/session admission remains a separate future gate. */
static inline bool lie_q8_k_parallel_pairs_bind(const lie_q8_k_parallel_pairs_binding *b,
    const lie_qwen_dense_request *r,lie_qwen_vector_plan *out) {
    lie_qwen_vector_plan p;
    if(!out || !lie_q8_k_row_pairs_bind(b,r,&p))return false;
    p.threads=128;
    *out=p;return true;
}
static inline bool lie_q8_k_parallel_pairs_graph_node(
    const lie_q8_k_parallel_pairs_binding *b,const lie_qwen_dense_request *r,unsigned arm,
    void *const *arguments,size_t count,const uint32_t grid[3],
    const uint32_t block[3],size_t dynamic_lds) {
    lie_qwen_vector_plan p;
    if(arm>1 || !arguments || count!=3 || !grid || !block || dynamic_lds ||
       !lie_q8_k_parallel_pairs_bind(b,r,&p) || grid[0]!=(arm?p.grid_x:r->m) ||
       grid[1]!=1 || grid[2]!=1 || block[0]!=(arm?128u:64u) || block[1]!=1 || block[2]!=1)
        return false;
    const uintptr_t expected[3]={(uintptr_t)b->weights,(uintptr_t)b->input,(uintptr_t)b->output};
    for(size_t i=0;i<3;++i){
        uintptr_t actual;
        if(!arguments[i])return false;
        memcpy(&actual,arguments[i],sizeof(actual));
        if(actual!=expected[i])return false;
    }
    return true;
}
#endif
