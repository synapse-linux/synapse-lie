/* SPDX-License-Identifier: MIT */
#include "lie/qwen4exp_memory_admission.h"
#include <stdio.h>

static lie_status fail(lie_error *e,lie_status status,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return status;
}

lie_status lie_qwen4exp_memory_admission_check(
    const lie_qwen4exp_memory_admission *a,uint64_t *combined_bytes,
    lie_error *e) {
    if(!a||!combined_bytes||!a->device_budget_bytes||!a->host_budget_bytes||
       a->integrated>1u)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp memory admission input");
    if(a->host_bytes>UINT64_MAX-a->device_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp combined memory plan overflows");
    const uint64_t combined=a->device_bytes+a->host_bytes;
    if(a->device_bytes>a->device_budget_bytes||a->host_bytes>a->host_budget_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp device or host plan exceeds its budget");
    if(a->integrated&&combined>a->device_budget_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp combined plan exceeds shared physical memory");
    *combined_bytes=combined;
    return LIE_OK;
}
