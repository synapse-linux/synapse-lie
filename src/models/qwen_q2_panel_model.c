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
    lie_qwen_q2_panel_plan p;
    if(!lie_qwen_q2_panel_plan_make(LIE_GGUF_Q2_K,2560,640,512,&p))
        return fail(e,LIE_INVALID,"Q2 panel layout plan is unavailable");
    const lie_gpu_weight_mirror_memory memory={m->device_free,m->host_total,
        m->host_available,m->session_bytes,m->deferred_scratch,
        (uint64_t)p.mirror_bytes*m->layers,m->sessions};
    return lie_gpu_weight_mirror_budget_make(&memory,out,e);
}
