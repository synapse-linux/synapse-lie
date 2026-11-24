/* SPDX-License-Identifier: MIT */
/* Shared automatic owner for the qualified two-wave Q8 CU-mode leaf. */
#include "lie/hip_qwen_vector.h"
#include "q8-cu-mode-probe.h"
#include <threads.h>

int lie_hip_qwen_q8_cu_mode_resident(void);
int lie_hip_qwen_q8_cu_mode_enqueue(const lie_q8_compact_scales_binding *,
    const lie_qwen_dense_request *,void *);

static once_flag initialization=ONCE_FLAG_INIT;
static int ready_status;
static void initialize(void) {
    ready_status=lie_hip_qwen_q8_cu_mode_resident();
}

int lie_hip_qwen_q8_vector_k_cooperative_automatic(const void *weights,
    const void *input,float *output,const lie_qwen_dense_request *request,void *stream) {
    lie_qwen_vector_plan plan;
    if(!lie_qwen_vector_k_cooperative_plan_make(request,&plan))
        return lie_hip_qwen_q8_vector_k_cooperative(weights,input,output,request,stream);
    call_once(&initialization,initialize);
    if(ready_status)return ready_status;
    const lie_q8_compact_scales_binding binding={weights,input,output,
        (size_t)request->m*80u*34u,80u*36u,(size_t)request->m*sizeof(float)};
    return lie_hip_qwen_q8_cu_mode_enqueue(&binding,request,stream);
}
