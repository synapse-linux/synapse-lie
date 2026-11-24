/* SPDX-License-Identifier: MIT */
/* Private shared-model screen; numerical/default provider objects stay exact. */
#include "lie/hip_qwen_vector.h"
#include "lie/kernel_plan.h"
#include "q8-cu-mode-probe.h"
#include <stdlib.h>
#include <threads.h>

int __real_lie_hip_qwen_q8_vector_k_cooperative(const void *,const void *,float *,
    const lie_qwen_dense_request *,void *);
int lie_q8_cu_mode_model_resident(void);

static once_flag initialization=ONCE_FLAG_INIT;
static bool selected;
static int ready_status;
static void initialize(void) {
    selected=lie_kernel_variant_enabled(false,getenv("LIE_DIAG_Q8_CU_MODE"));
    ready_status=lie_q8_cu_mode_model_resident();
}

int __wrap_lie_hip_qwen_q8_vector_k_cooperative(const void *weights,const void *input,
    float *output,const lie_qwen_dense_request *request,void *queue) {
    lie_qwen_vector_plan plan;
    if(!lie_qwen_vector_k_cooperative_plan_make(request,&plan))
        return __real_lie_hip_qwen_q8_vector_k_cooperative(weights,input,output,request,queue);
    /* Both arms bind the exact private module once. No error fallback or
     * environment parsing in the operator's repeated hot path. */
    call_once(&initialization,initialize);
    if(ready_status)return ready_status;
    if(!selected)
        return __real_lie_hip_qwen_q8_vector_k_cooperative(weights,input,output,request,queue);
    const lie_q8_compact_scales_binding binding={weights,input,output,
        (size_t)request->m*80u*34u,80u*36u,(size_t)request->m*sizeof(float)};
    return lie_qualify_q8_cu_mode(&binding,request,queue);
}
