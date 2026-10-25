/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q8_K_PLANAR_BINDING_H
#define LIE_QUALIFY_Q8_K_PLANAR_BINDING_H
#include "lie/qwen_q8_planar.h"
#include "lie/qwen_vector.h"

/* CPU-only borrowed device-address checks. No dereference, allocation,
 * packing, wait, model selection or lifetime ownership is implied. */
typedef struct {
    const void *mirror,*input;
    float *output;
    size_t mirror_bytes,input_bytes,output_bytes;
} lie_q8_k_planar_binding;

static inline bool lie_q8_k_planar_span(const void *pointer,size_t bytes) {
    const uintptr_t at=(uintptr_t)pointer;
    return pointer&&bytes&&at%4==0&&at<=UINTPTR_MAX-bytes;
}
static inline bool lie_q8_k_planar_disjoint(const void *a,size_t an,
                                           const void *b,size_t bn) {
    return (uintptr_t)a+an<=(uintptr_t)b || (uintptr_t)b+bn<=(uintptr_t)a;
}
static inline bool lie_q8_k_planar_bind(const lie_q8_k_planar_binding *b,
    const lie_qwen_dense_request *r,const lie_qwen_q8_planar_plan *p,
    lie_qwen_vector_plan *out) {
    lie_qwen_vector_plan route;
    if(!b||!r||!out||!lie_qwen_q8_planar_plan_valid(p)||
       r->m!=p->m||r->k!=p->k||
       !lie_qwen_vector_k_cooperative_plan_make(r,&route)||
       route.threads!=64||route.grid_x!=p->m||route.grid_y!=1||
       b->mirror_bytes<p->mirror_bytes||
       b->input_bytes<(size_t)p->input_stride*36||
       b->output_bytes<(size_t)p->m*sizeof(float)||
       !lie_q8_k_planar_span(b->mirror,b->mirror_bytes)||
       !lie_q8_k_planar_span(b->input,b->input_bytes)||
       !lie_q8_k_planar_span(b->output,b->output_bytes)||
       !lie_q8_k_planar_disjoint(b->mirror,b->mirror_bytes,b->input,b->input_bytes)||
       !lie_q8_k_planar_disjoint(b->mirror,b->mirror_bytes,b->output,b->output_bytes)||
       !lie_q8_k_planar_disjoint(b->input,b->input_bytes,b->output,b->output_bytes))
        return false;
    *out=route;
    return true;
}
#endif
