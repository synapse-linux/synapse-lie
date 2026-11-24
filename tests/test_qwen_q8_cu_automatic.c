/* SPDX-License-Identifier: MIT */
/* Actual normal C17 entry with borrowed-argument and enqueue-error intercepts. */
#include "lie/hip_qwen_vector.h"
#include "q8-cu-mode-probe.h"
#include <assert.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <threads.h>

static atomic_uint residency_calls,cu_calls,native_calls;
static int residency_error,enqueue_error;
static const void *weights=(void *)(uintptr_t)0x10000000;
static const void *input=(void *)(uintptr_t)0x20000000;
static float *output=(float *)(uintptr_t)0x30000000;
static void *stream=(void *)(uintptr_t)0x40000000;

int lie_hip_qwen_q8_cu_mode_resident(void) {
    atomic_fetch_add(&residency_calls,1);
    return residency_error;
}
int lie_hip_qwen_q8_vector_k_cooperative(const void *w,const void *x,float *y,
    const lie_qwen_dense_request *r,void *q) {
    (void)r;
    assert(w==weights&&x==input&&y==output&&q==stream);
    atomic_fetch_add(&native_calls,1);
    return -9;
}
int lie_hip_qwen_q8_cu_mode_enqueue(const lie_q8_compact_scales_binding *b,
    const lie_qwen_dense_request *r,void *q) {
    lie_qwen_vector_plan plan;
    assert(lie_q8_compact_scales_bind(b,r,&plan));
    assert(b->weights==weights&&b->input==input&&b->output==output&&q==stream);
    assert(b->weight_bytes==(size_t)r->m*80u*34u&&b->input_bytes==80u*36u);
    assert(b->output_bytes==(size_t)r->m*sizeof(float)&&plan.threads==64);
    atomic_fetch_add(&cu_calls,1);
    return enqueue_error;
}
static int submit(void *unused) {
    (void)unused;
    for(unsigned shape=0;shape<2;++shape) {
        lie_qwen_dense_request r={LIE_GGUF_Q8_0,2560,shape?13312:16384,1,false,0};
        assert(lie_hip_qwen_q8_vector_k_cooperative_automatic(
            weights,input,output,&r,stream)==residency_error);
    }
    return 0;
}
int main(int argc,char **argv) {
    assert(argc==1||(argc==2&&!strcmp(argv[1],"failed-residency")));
    residency_error=argc==2?-3:0;
    /* Unsupported requests never initialize the CU module. */
    for(unsigned shape=0;shape<2;++shape)for(unsigned defect=0;defect<6;++defect) {
        lie_qwen_dense_request r={LIE_GGUF_Q8_0,2560,shape?13312:16384,1,false,0};
        switch(defect){case 0:r.prefill=true;break;case 1:r.rows=2;break;
            case 2:r.storage_type=LIE_GGUF_F16;break;case 3:r.k=2048;break;
            case 4:r.m=640;break;default:r.rows=0;break;}
        assert(lie_hip_qwen_q8_vector_k_cooperative_automatic(weights,input,output,&r,stream)==-9);
    }
    assert(lie_hip_qwen_q8_vector_k_cooperative_automatic(weights,input,output,NULL,stream)==-9);
    assert(atomic_load(&native_calls)==13&&atomic_load(&residency_calls)==0);
    thrd_t threads[8];
    for(unsigned i=0;i<8;++i)assert(thrd_create(&threads[i],submit,NULL)==thrd_success);
    for(unsigned i=0;i<8;++i){int code=-1;assert(thrd_join(threads[i],&code)==thrd_success&&code==0);}
    assert(atomic_load(&residency_calls)==1&&atomic_load(&native_calls)==13);
    assert(atomic_load(&cu_calls)==(residency_error?0u:16u));
    enqueue_error=-7;
    lie_qwen_dense_request r={LIE_GGUF_Q8_0,2560,16384,1,false,0};
    assert(lie_hip_qwen_q8_vector_k_cooperative_automatic(weights,input,output,&r,stream)==
        (residency_error?-3:-7));
    assert(atomic_load(&residency_calls)==1&&atomic_load(&native_calls)==13);
    puts("{\"passed\":true,\"GPU_used\":false,\"automatic\":true,\"fallbacks\":13,\"threads\":8,\"once_queries\":1,\"no_error_fallback\":true}");
    return 0;
}
