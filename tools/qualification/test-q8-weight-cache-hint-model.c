/* SPDX-License-Identifier: MIT */
/* Real private C17 boundary, numerical leaves replaced by argument recorders. */
#include "lie/hip_qwen_vector.h"
#include "lie/kernel_plan.h"
#include "q8-weight-cache-hint-probe.h"
#include <assert.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <threads.h>

static atomic_uint native_calls,hint_calls,fallback_calls,parent_queries,hint_queries;
static int parent_error,hint_error,enqueue_error;
static const void *weights=(void *)(uintptr_t)0x10000000;
static const void *input=(void *)(uintptr_t)0x20000000;
static float *output=(float *)(uintptr_t)0x30000000;
static void *stream=(void *)(uintptr_t)0x40000000;

int lie_hip_qwen_q8_cu_mode_resident(void) {
    atomic_fetch_add(&parent_queries,1);return parent_error;
}
int lie_hip_qwen_q8_weight_cache_hint_resident(void) {
    atomic_fetch_add(&hint_queries,1);return hint_error;
}
int lie_hip_qwen_q8_vector_k_cooperative(const void *w,const void *x,
    float *y,const lie_qwen_dense_request *r,void *q) {
    (void)r;
    assert(w==weights&&x==input&&y==output&&q==stream);
    atomic_fetch_add(&fallback_calls,1);return enqueue_error;
}
static int record(const lie_q8_compact_scales_binding *b,
    const lie_qwen_dense_request *r,void *q) {
    lie_qwen_vector_plan plan;
    assert(lie_q8_compact_scales_bind(b,r,&plan));
    assert(b->weights==weights&&b->input==input&&b->output==output&&q==stream);
    assert(plan.threads==64&&plan.grid_x==r->m&&plan.grid_y==1);
    return enqueue_error;
}
int lie_hip_qwen_q8_cu_mode_enqueue(const lie_q8_compact_scales_binding *b,
    const lie_qwen_dense_request *r,void *q) {
    atomic_fetch_add(&native_calls,1);return record(b,r,q);
}
int lie_hip_qwen_q8_weight_cache_hint_enqueue(const lie_q8_compact_scales_binding *b,
    const lie_qwen_dense_request *r,void *q) {
    atomic_fetch_add(&hint_calls,1);return record(b,r,q);
}
static int submit(void *unused) {
    (void)unused;
    const int status=parent_error?parent_error:hint_error;
    for(unsigned m=0;m<2;++m)for(unsigned i=0;i<16;++i) {
        lie_qwen_dense_request r={LIE_GGUF_Q8_0,2560,m?13312:16384,1,false,0};
        assert(lie_hip_qwen_q8_vector_k_cooperative_automatic(
            weights,input,output,&r,stream)==status);
    }
    return 0;
}
int main(int argc,char **argv) {
    assert(argc==1||(argc==2&&(!strcmp(argv[1],"failed-parent")||!strcmp(argv[1],"failed-hint"))));
    if(argc==2){parent_error=!strcmp(argv[1],"failed-parent")?-11:0;hint_error=parent_error?0:-3;}
    const bool selected=lie_kernel_variant_enabled(false,getenv("LIE_DIAG_Q8_WEIGHT_CACHE_HINT"));
    enqueue_error=-9;
    for(unsigned m=0;m<2;++m)for(unsigned defect=0;defect<6;++defect) {
        lie_qwen_dense_request r={LIE_GGUF_Q8_0,2560,m?13312:16384,1,false,0};
        switch(defect){case 0:r.prefill=true;break;case 1:r.rows=2;break;
            case 2:r.storage_type=LIE_GGUF_F16;break;case 3:r.k=2048;break;
            case 4:r.m=640;break;default:r.rows=0;break;}
        assert(lie_hip_qwen_q8_vector_k_cooperative_automatic(weights,input,output,&r,stream)==-9);
    }
    assert(lie_hip_qwen_q8_vector_k_cooperative_automatic(weights,input,output,NULL,stream)==-9);
    assert(atomic_load(&fallback_calls)==13&&!atomic_load(&parent_queries)&&!atomic_load(&hint_queries));
    lie_qwen_dense_request r={LIE_GGUF_Q8_0,2560,16384,1,false,0};
    enqueue_error=0;
    thrd_t threads[8];
    for(unsigned i=0;i<8;++i)assert(thrd_create(&threads[i],submit,NULL)==thrd_success);
    for(unsigned i=0;i<8;++i){int code=-1;assert(thrd_join(threads[i],&code)==thrd_success&&code==0);}
    const bool failed=parent_error||hint_error;
    assert(atomic_load(&parent_queries)==1&&atomic_load(&hint_queries)==(parent_error?0u:1u));
    assert(atomic_load(&hint_calls)==(!failed&&selected?256u:0u));
    assert(atomic_load(&native_calls)==(!failed&&!selected?256u:0u));
    /* Native owner initialization remains ahead of the leaf binding in BOTH
     * arms. These calls test that real owner, rather than a replacement mock. */
    assert(lie_hip_qwen_q8_vector_k_cooperative_automatic(NULL,input,output,&r,stream)==(parent_error?parent_error:-1));
    assert(lie_hip_qwen_q8_vector_k_cooperative_automatic(weights,weights,output,&r,stream)==(parent_error?parent_error:-1));
    enqueue_error=-7;
    assert(lie_hip_qwen_q8_vector_k_cooperative_automatic(weights,input,output,&r,stream)==
        (parent_error?parent_error:hint_error?hint_error:-7));
    assert(atomic_load(&parent_queries)==1&&atomic_load(&hint_queries)==(parent_error?0u:1u));
    assert(atomic_load(&hint_calls)==(!failed&&selected?257u:0u));
    assert(atomic_load(&native_calls)==(!failed&&!selected?257u:0u));
    assert(atomic_load(&fallback_calls)==13);
    puts("{\"passed\":true,\"GPU_used\":false,\"actual_C17_boundary\":true,\"threads\":8,\"matched_submissions\":256,\"unsupported_fallbacks\":13,\"invalid_spans\":2,\"sticky_residency\":true,\"no_error_fallback\":true}");
}
