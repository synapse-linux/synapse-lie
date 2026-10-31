/* SPDX-License-Identifier: MIT */
#include "lie/gpu_weight_mirror_budget.h"
#include <stdio.h>
static lie_status fail(lie_error *e,lie_status rc,const char *message) {
    if(e)snprintf(e->message,sizeof e->message,"%s",message);
    return rc;
}
lie_status lie_gpu_weight_mirror_budget_make(const lie_gpu_weight_mirror_memory *m,
    lie_gpu_weight_mirror_budget *out,lie_error *e) {
    if(!m||!out||!m->sessions||m->sessions>8||!m->mirror_bytes)
        return fail(e,LIE_INVALID,"Invalid weight mirror memory geometry");
    if(!m->device_free||!m->host_total||!m->host_available||
       m->host_available>m->host_total||!m->session_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Weight mirror memory observation is unavailable");
    if(m->session_bytes>UINT64_MAX/m->sessions)
        return fail(e,LIE_RESOURCE_LIMIT,"Weight mirror session memory overflows");
    const uint64_t future=m->session_bytes*m->sessions;
    const uint64_t available=m->device_free<m->host_available?m->device_free:m->host_available;
    const lie_memory_live_options options={LIE_MEMORY_LIVE_ABI,sizeof options,0,0};
    const lie_memory_live_observation observation={.device_free_bytes=m->device_free,
        .device_total_bytes=m->host_total,.host_total_bytes=m->host_total,
        .host_available_bytes=available,.host_known=1,.integrated=1};
    lie_memory_live_result capacity;
    const lie_status rc=lie_memory_live_calculate(&options,&observation,&capacity,e);
    if(rc!=LIE_OK)return rc;
    uint64_t left=capacity.available_bytes;
    const uint64_t deductions[]={future,m->deferred_scratch,m->mirror_bytes};
    for(size_t i=0;i<sizeof deductions/sizeof deductions[0];++i) {
        if(deductions[i]>left)
            return fail(e,LIE_RESOURCE_LIMIT,"Weight mirrors exceed model memory headroom");
        left-=deductions[i];
    }
    *out=(lie_gpu_weight_mirror_budget){m->mirror_bytes,future,m->deferred_scratch,
        capacity.selected_reserve_bytes,available};
    return LIE_OK;
}
