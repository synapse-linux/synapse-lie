/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q8_K_ROW_PAIRS_BINDING_H
#define LIE_QUALIFY_Q8_K_ROW_PAIRS_BINDING_H
#include "lie/qwen_vector.h"
#include <string.h>
/* Qualification-only borrowed spans. No model registration or ownership. */
typedef struct {
    const void *weights,*input;
    float *output;
    size_t weight_bytes,input_bytes,output_bytes;
} lie_q8_k_row_pairs_binding;
static inline bool lie_q8_k_rows_span(const void *p,size_t n,unsigned alignment) {
    return p&&n&&(uintptr_t)p%alignment==0&&(uintptr_t)p<=UINTPTR_MAX-n;
}
static inline bool lie_q8_k_rows_disjoint(const void *a,size_t an,const void *b,size_t bn) {
    return(uintptr_t)a+an<=(uintptr_t)b||(uintptr_t)b+bn<=(uintptr_t)a;
}
static inline bool lie_q8_k_row_pairs_bind(const lie_q8_k_row_pairs_binding *b,
    const lie_qwen_dense_request *r,lie_qwen_vector_plan *out) {
    lie_qwen_vector_plan p;
    if(!b||!r||!out||!lie_qwen_vector_k_cooperative_plan_make(r,&p)||
       p.grid_x!=r->m||p.grid_y!=1||p.threads!=64||r->m%2||
       b->weight_bytes<(size_t)r->m*80*34||b->input_bytes<80*36||
       b->output_bytes<(size_t)r->m*4||
       !lie_q8_k_rows_span(b->weights,b->weight_bytes,2)||
       !lie_q8_k_rows_span(b->input,b->input_bytes,4)||
       !lie_q8_k_rows_span(b->output,b->output_bytes,4)||
       !lie_q8_k_rows_disjoint(b->weights,b->weight_bytes,b->input,b->input_bytes)||
       !lie_q8_k_rows_disjoint(b->weights,b->weight_bytes,b->output,b->output_bytes)||
       !lie_q8_k_rows_disjoint(b->input,b->input_bytes,b->output,b->output_bytes))return false;
    p.grid_x/=2;
    *out=p;return true;
}
static inline bool lie_q8_k_row_pairs_graph_node(
    const lie_q8_k_row_pairs_binding *b,const lie_qwen_dense_request *r,unsigned arm,
    void *const *arguments,size_t count,const uint32_t grid[3],
    const uint32_t block[3],size_t dynamic_lds) {
    lie_qwen_vector_plan p;
    if(arm>1||!arguments||count!=3||!grid||!block||dynamic_lds||
       !lie_q8_k_row_pairs_bind(b,r,&p)||grid[0]!=(arm?p.grid_x:r->m)||
       grid[1]!=1||grid[2]!=1||block[0]!=64||block[1]!=1||block[2]!=1)return false;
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
