/* SPDX-License-Identifier: MIT */
/* Private matched screen at the existing semantic ordinary-AR C17 boundary.
 * Both arms retain the selected provider, borrowed spans and original fallback.
 * This is not a production selector or permission to enter from an MTP caller. */
#include "lie/hip_qwen_vector.h"
#include "lie/kernel_plan.h"
#include "q8-weight-cache-hint-probe.h"
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <threads.h>

int __real_lie_hip_qwen_q8_vector_k_cooperative_automatic(const void *,const void *,
    float *,const lie_qwen_dense_request *,void *);
int lie_hip_qwen_q8_cu_mode_resident(void);
int lie_hip_qwen_q8_weight_cache_hint_resident(void);
int lie_hip_qwen_q8_weight_cache_hint_enqueue(const lie_q8_compact_scales_binding *,
    const lie_qwen_dense_request *,void *);

static once_flag initialization=ONCE_FLAG_INIT;
static bool selected,report_counts;
static int ready_status;
static atomic_ullong native_calls,hint_calls,failed_calls;

static void report(void) {
    fprintf(stderr,"{\"event\":\"q8_weight_cache_hint_model\",\"selected\":%s,"
        "\"native_submissions\":%llu,\"hint_submissions\":%llu,\"failed_submissions\":%llu}\n",
        selected?"true":"false",(unsigned long long)atomic_load(&native_calls),
        (unsigned long long)atomic_load(&hint_calls),
        (unsigned long long)atomic_load(&failed_calls));
}

static void initialize(void) {
    selected=lie_kernel_variant_enabled(false,getenv("LIE_DIAG_Q8_WEIGHT_CACHE_HINT"));
    report_counts=lie_kernel_variant_enabled(false,getenv("LIE_DIAG_Q8_WEIGHT_CACHE_HINT_COUNTS"));
    /* Eager model warmup owns initialization before graph capture. Bind both
     * exact modules in both arms; never use successful residency as launch proof. */
    ready_status=lie_hip_qwen_q8_cu_mode_resident();
    if(!ready_status)ready_status=lie_hip_qwen_q8_weight_cache_hint_resident();
    if(report_counts&&atexit(report))ready_status=-3;
}

int __wrap_lie_hip_qwen_q8_vector_k_cooperative_automatic(const void *weights,
    const void *input,float *output,const lie_qwen_dense_request *request,void *stream) {
    lie_qwen_vector_plan plan;
    if(!lie_qwen_vector_k_cooperative_plan_make(request,&plan))
        return __real_lie_hip_qwen_q8_vector_k_cooperative_automatic(
            weights,input,output,request,stream);
    const lie_q8_compact_scales_binding binding={weights,input,output,
        (size_t)request->m*80u*34u,80u*36u,(size_t)request->m*sizeof(float)};
    if(!lie_q8_compact_scales_bind(&binding,request,&plan))return -1;
    call_once(&initialization,initialize);
    if(ready_status)return ready_status;
    const int status=selected
        ?lie_hip_qwen_q8_weight_cache_hint_enqueue(&binding,request,stream)
        :__real_lie_hip_qwen_q8_vector_k_cooperative_automatic(
            weights,input,output,request,stream);
    if(report_counts) {
        atomic_fetch_add(selected?&hint_calls:&native_calls,1);
        if(status)atomic_fetch_add(&failed_calls,1);
    }
    /* A submitted or failed candidate is never followed by another launch. */
    return status;
}
