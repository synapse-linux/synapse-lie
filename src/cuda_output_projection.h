/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_OUTPUT_PROJECTION_H
#define LIE_CUDA_OUTPUT_PROJECTION_H
#include "lie/cuda_hc.h"
#include <stdio.h>
/* A composed branch may retain decode K slices for the next HC. In this
 * composition only, output_f32 selects FP32 [split_k,m,n], not a reduced
 * FP32 matrix. The standalone QMM API keeps its existing semantics. */
static inline lie_status lie_cuda_output_plan(const lie_cuda_qmm_args *a,lie_cuda_qmm_sizes *s,lie_error *e) {
    lie_status r=lie_cuda_qmm_plan(a,s,e);if(r!=LIE_OK)return r;
    if(a->output_f32) {
        if(a->mode || s->split_k<=1) {
            if(e)snprintf(e->message,sizeof(e->message),"Output slices require split-K decode");
            return LIE_INVALID;
        }
        s->output_bytes*=s->split_k;
    }
    return LIE_OK;
}
static inline lie_status lie_cuda_output_validate(const lie_cuda_qmm_args *a,lie_cuda_qmm_sizes *s,lie_error *e) {
    lie_status r=lie_cuda_output_plan(a,s,e);if(r!=LIE_OK)return r;
    return a->output_f32?lie_cuda_qmm_partials_validate(a,s->split_k,s,e):lie_cuda_qmm_validate(a,s,e);
}
static inline lie_status lie_cuda_output_guard_validate(const lie_cuda_qmm_args *a,lie_cuda_span g,lie_error *e) {
    lie_cuda_qmm_sizes s;lie_status r=lie_cuda_output_plan(a,&s,e);if(r!=LIE_OK)return r;
    return a->output_f32?lie_cuda_qmm_partials_guard_validate(a,s.split_k,g,e):lie_cuda_qmm_guard_validate(a,g,e);
}
/* Validated descriptors only. Original glue.py mode4 and LIE mode3 both sum
 * FP32 slices in index order, round once, then blend with one BF16 FMA. */
static inline void lie_cuda_output_writeback(const lie_cuda_qmm_args *a,lie_cuda_hc_writeback_args *w) {
    w->mode=1;w->parts=0;w->branch=a->output;
    if(a->output_f32) {
        lie_cuda_qmm_sizes s={0};(void)lie_cuda_qmm_plan(a,&s,NULL);
        w->mode=3;w->parts=s.split_k;
    }
}
#endif
