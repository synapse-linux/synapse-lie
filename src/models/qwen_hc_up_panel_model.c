/* SPDX-License-Identifier: MIT */
#include "lie/qwen_hc_up_panel_model.h"
#include "lie/gguf.h"
#include "../../kernels/hip/qwen_flash/hc_up_panel_layout.h"
#include <stdio.h>
#include <string.h>
static lie_status fail(lie_error *e,lie_status rc,const char *message) {
    if(e)snprintf(e->message,sizeof e->message,"%s",message);
    return rc;
}
lie_status lie_qwen_hc_up_panel_mode_parse(const char *s,
    lie_qwen_hc_up_panel_mode *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing HC panel mode output");
    lie_qwen_hc_up_panel_mode mode=LIE_QWEN_HC_UP_PANEL_DISABLED;
    if(s&&strcmp(s,"0")) {
        if(!strcmp(s,"prepared-native"))mode=LIE_QWEN_HC_UP_PANEL_RESIDENT_NATIVE;
        else if(!strcmp(s,"1"))mode=LIE_QWEN_HC_UP_PANEL_RESIDENT_PANEL;
        else return fail(e,LIE_INVALID,"Invalid HC panel diagnostic mode");
    }
    *out=mode;return LIE_OK;
}
lie_status lie_qwen_hc_up_panel_mode_resolve(bool automatic,bool diagnostic,
    const char *setting,lie_qwen_hc_up_panel_mode *out,lie_error *e) {
    if(diagnostic)return lie_qwen_hc_up_panel_mode_parse(setting,out,e);
    if(!out)return fail(e,LIE_INVALID,"Missing HC panel mode output");
    *out=automatic?LIE_QWEN_HC_UP_PANEL_RESIDENT_PANEL:LIE_QWEN_HC_UP_PANEL_DISABLED;
    return LIE_OK;
}
bool lie_qwen_hc_up_panel_source_plan(uint32_t type,uint32_t original,
    size_t m,size_t k,uint32_t experts,const void *source,size_t bytes,
    uint64_t generation,lie_gpu_weight_mirror_source *out) {
    const uintptr_t address=(uintptr_t)source;
    if(!out||type!=LIE_GGUF_F16||original!=LIE_GGUF_F16||
       m!=LIE_HC_UP_PANEL_ROWS||k!=LIE_HC_UP_PANEL_K||experts!=1||
       !address||address%16||bytes<LIE_HC_UP_PANEL_BYTES||
       address>UINTPTR_MAX-bytes||!generation)return false;
    *out=(lie_gpu_weight_mirror_source){source,bytes,LIE_HC_UP_PANEL_BYTES,
        generation,LIE_QWEN_HC_UP_PANEL_LAYOUT_V1,16};
    return true;
}
lie_status lie_qwen_hc_up_panel_budget_make(const lie_gpu_weight_mirror_memory *m,
    uint32_t slots,lie_gpu_weight_mirror_budget *out,lie_error *e) {
    if(!m||!slots||slots>LIE_QWEN_HC_UP_PANEL_MAX_SLOTS)
        return fail(e,LIE_INVALID,"Invalid HC panel actual tensor count");
    const uint64_t bytes=(uint64_t)slots*LIE_HC_UP_PANEL_BYTES;
    if(m->mirror_bytes!=bytes)
        return fail(e,LIE_INVALID,"HC panel tensor bytes differ from inventory");
    return lie_gpu_weight_mirror_budget_make(m,out,e);
}
lie_status lie_qwen_hc_up_panel_lookup(lie_gpu_weight_mirror_owner *o,
    const lie_gpu_weight_mirror_borrow *b,uint32_t slot,const void *source,
    uint32_t rows,uint32_t kind,bool ordinary,bool target,
    lie_gpu_weight_mirror_view *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing HC panel borrowed view");
    lie_gpu_weight_mirror_view v;
    lie_status rc=slot==UINT32_MAX?lie_gpu_weight_mirror_find(o,b,source,&v,e):
        lie_gpu_weight_mirror_lookup(o,b,slot,source,&v,e);
    if(rc)return rc;
    if(!ordinary||!target||rows!=2048||kind>1)
        return fail(e,LIE_UNSUPPORTED,"HC panel consumer is outside the model scope");
    if(v.layout!=LIE_QWEN_HC_UP_PANEL_LAYOUT_V1||v.alignment!=16||
       v.mirror_bytes!=LIE_HC_UP_PANEL_BYTES)
        return fail(e,LIE_INVALID,"HC panel layout identity differs");
    *out=v;return LIE_OK;
}
