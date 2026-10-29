/* SPDX-License-Identifier: MIT */
#include "lie/qwen_q2_panel_model.h"
#include "lie/gguf.h"
#include "lie/memory_live.h"
#include "lie/kernel_plan.h"
#include <stdio.h>
#include <string.h>
lie_qwen_q2_panel_model_mode lie_qwen_q2_panel_model_mode_parse(const char *setting) {
    return lie_qwen_q2_panel_model_mode_resolve(false,setting);
}
lie_qwen_q2_panel_model_mode lie_qwen_q2_panel_model_mode_resolve(
    bool short_default,const char *setting) {
    if(!setting)return short_default?LIE_QWEN_Q2_PANEL_MODEL_SHORT_PREFILL:
        LIE_QWEN_Q2_PANEL_MODEL_DISABLED;
    if(setting && strcmp(setting,"1")==0)
        return LIE_QWEN_Q2_PANEL_MODEL_RESIDENT_PANEL;
    if(setting && strcmp(setting,"prepared-native")==0)
        return LIE_QWEN_Q2_PANEL_MODEL_RESIDENT_NATIVE;
    if(strcmp(setting,"short-prefill")==0)
        return LIE_QWEN_Q2_PANEL_MODEL_SHORT_PREFILL;
    return LIE_QWEN_Q2_PANEL_MODEL_DISABLED;
}
bool lie_qwen_q2_panel_model_context_allowed(lie_qwen_q2_panel_model_mode mode,
    uint32_t prefix,uint32_t rows,uint32_t capacity,bool ordinary) {
    if(!ordinary||rows!=2048||
       (mode!=LIE_QWEN_Q2_PANEL_MODEL_RESIDENT_PANEL&&
        mode!=LIE_QWEN_Q2_PANEL_MODEL_SHORT_PREFILL))return false;
    const lie_kernel_context_scope range={2048,
        mode==LIE_QWEN_Q2_PANEL_MODEL_SHORT_PREFILL?8192u:UINT32_MAX};
    return lie_kernel_context_allowed(&range,prefix,rows,capacity);
}
static lie_status fail(lie_error *e,lie_status rc,const char *message) {
    if(e)snprintf(e->message,sizeof e->message,"%s",message);
    return rc;
}
bool lie_qwen_q2_panel_model_source_plan(uint32_t type,size_t m,size_t stored_k,
    size_t logical_k,uint32_t experts,lie_qwen_q2_panel_plan *out) {
    lie_qwen_q2_panel_plan plan;
    if(!out||!lie_qwen_q2_panel_plan_make(type,m,logical_k,experts,&plan)||
       stored_k!=plan.physical_k)return false;
    *out=plan;return true;
}
lie_status lie_qwen_q2_panel_budget_make(const lie_qwen_q2_panel_memory *m,
    lie_qwen_q2_panel_budget *out,lie_error *e) {
    if(!m||!out||m->layers!=48||!m->sessions||m->sessions>8)
        return fail(e,LIE_INVALID,"Invalid Q2 panel model memory geometry");
    if(!m->device_free||!m->host_total||!m->host_available||
       m->host_available>m->host_total||!m->session_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Q2 panel memory observation is unavailable");
    lie_qwen_q2_panel_plan p;
    if(!lie_qwen_q2_panel_plan_make(LIE_GGUF_Q2_K,2560,640,512,&p))
        return fail(e,LIE_INVALID,"Q2 panel layout plan is unavailable");
    const uint64_t bytes=(uint64_t)p.mirror_bytes*m->layers;
    if(m->session_bytes>UINT64_MAX/m->sessions)
        return fail(e,LIE_RESOURCE_LIMIT,"Q2 panel session memory overflows");
    const uint64_t future=m->session_bytes*m->sessions;
    const uint64_t available=m->device_free<m->host_available?m->device_free:m->host_available;
    const lie_memory_live_options options={LIE_MEMORY_LIVE_ABI,sizeof(options),0,0};
    const lie_memory_live_observation observation={.device_free_bytes=m->device_free,
        .device_total_bytes=m->host_total,.host_total_bytes=m->host_total,
        .host_available_bytes=available,.host_known=1,.integrated=1};
    lie_memory_live_result capacity;
    const lie_status status=lie_memory_live_calculate(&options,&observation,&capacity,e);
    if(status!=LIE_OK)return status;
    uint64_t left=capacity.available_bytes;
    const uint64_t deductions[]={future,m->deferred_scratch,bytes};
    for(size_t i=0;i<sizeof deductions/sizeof deductions[0];++i) {
        if(deductions[i]>left)
            return fail(e,LIE_RESOURCE_LIMIT,"Q2 panel mirrors exceed model memory headroom");
        left-=deductions[i];
    }
    const lie_qwen_q2_panel_budget b={bytes,future,m->deferred_scratch,
        capacity.selected_reserve_bytes,available};
    *out=b;return LIE_OK;
}
