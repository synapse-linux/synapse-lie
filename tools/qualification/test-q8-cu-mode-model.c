/* SPDX-License-Identifier: MIT */
/* Actual shared C17 submit: phase/fallback,borrowed args,once and sticky errors. */
#include "lie/hip_qwen_vector.h"
#include "lie/kernel_plan.h"
#include "q8-cu-mode-probe.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

int __wrap_lie_hip_qwen_q8_vector_k_cooperative(const void *,const void *,float *,
    const lie_qwen_dense_request *,void *);
static unsigned native_calls,cu_calls,residency_calls;
static const void *seen_weights,*seen_input;
static float *seen_output;
static const lie_qwen_dense_request *seen_request;
static void *seen_queue;
static int injected_error;
int lie_q8_cu_mode_model_resident(void) {
    ++residency_calls;
    return getenv("LIE_TEST_RESIDENCY_FAIL")?-3:0;
}
static int record(const void *w,const void *x,float *y,const lie_qwen_dense_request *r,void *q) {
    seen_weights=w;seen_input=x;seen_output=y;seen_request=r;seen_queue=q;return injected_error;
}
int __real_lie_hip_qwen_q8_vector_k_cooperative(const void *w,const void *x,float *y,
    const lie_qwen_dense_request *r,void *q) {
    ++native_calls;return record(w,x,y,r,q);
}
int lie_qualify_q8_cu_mode(const lie_q8_compact_scales_binding *b,
    const lie_qwen_dense_request *r,void *q) {
    ++cu_calls;
    assert(b->weight_bytes==(size_t)r->m*80*34&&b->input_bytes==80*36&&b->output_bytes==(size_t)r->m*4);
    return record(b->weights,b->input,b->output,r,q);
}
int main(void) {
    const bool selected=lie_kernel_variant_enabled(false,getenv("LIE_DIAG_Q8_CU_MODE"));
    const bool failed=getenv("LIE_TEST_RESIDENCY_FAIL")!=NULL;
    const void *w=(void *)(uintptr_t)0x10000000,*x=(void *)(uintptr_t)0x20000000;
    float *y=(float *)(uintptr_t)0x30000000;void *q=(void *)(uintptr_t)0x40000000;
    unsigned checks=0;
    for(unsigned shape=0;shape<2;++shape) {
        lie_qwen_dense_request r={LIE_GGUF_Q8_0,2560,shape?13312:16384,1,false,0};
        for(unsigned iteration=0;iteration<3;++iteration) {
            injected_error=iteration==2?-7:0;
            unsigned n=native_calls,c=cu_calls;
            const int rc=__wrap_lie_hip_qwen_q8_vector_k_cooperative(w,x,y,&r,q);
            assert(rc==(failed?-3:injected_error));
            assert(native_calls==n+(!failed&&!selected)&&cu_calls==c+(!failed&&selected));
            assert(residency_calls==1);
            if(!failed)assert(seen_weights==w&&seen_input==x&&seen_output==y&&seen_request==&r&&seen_queue==q);
            ++checks;
        }
        for(unsigned defect=0;defect<6;++defect) {
            lie_qwen_dense_request bad=r;
            switch(defect){case 0:bad.prefill=true;break;case 1:bad.rows=2;break;
                case 2:bad.storage_type=1;break;case 3:bad.k=2048;break;
                case 4:bad.m=640;break;default:bad.rows=0;break;}
            unsigned n=native_calls,c=cu_calls;
            assert(__wrap_lie_hip_qwen_q8_vector_k_cooperative(w,x,y,&bad,q)==injected_error);
            assert(native_calls==n+1&&cu_calls==c&&residency_calls==1);++checks;
        }
    }
    unsigned n=native_calls,c=cu_calls;
    assert(__wrap_lie_hip_qwen_q8_vector_k_cooperative(w,x,y,NULL,q)==injected_error);
    assert(native_calls==n+1&&cu_calls==c&&residency_calls==1);
    printf("{\"passed\":true,\"GPU_used\":false,\"actual_C17_entry_checks\":%u,\"once_queries\":%u,\"selected\":%s,\"residency_failure\":%s,\"sticky_errors\":true}\n",
        checks+1,residency_calls,selected?"true":"false",failed?"true":"false");
}
