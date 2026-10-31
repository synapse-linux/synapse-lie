/* SPDX-License-Identifier: MIT */
#include "lie/qwen_q2_panel_owner.h"
#include "lie/qwen_matrix.h"
#include <stdio.h>
static lie_status fail(lie_error *e,lie_status rc,const char *message) {
    if(e)snprintf(e->message,sizeof e->message,"%s",message);
    return rc;
}
bool lie_qwen_q2_panel_plan_make(uint32_t type,size_t m,size_t k,
    uint32_t experts,lie_qwen_q2_panel_plan *out) {
    if(!out||type!=LIE_GGUF_Q2_K||m!=2560||k!=640||experts!=512)return false;
    const size_t source_bytes=m*((k+255)/256)*84*experts;
    const lie_qwen_q2_panel_plan p={.abi_version=1,.storage_type=type,
      .m=2560,.logical_k=640,.physical_k=768,.experts=512,
      .panel_rows=128,.panel_bytes=32256,.pack_grid=10240,.pack_threads=256,
      .source_bytes=source_bytes,.mirror_bytes=source_bytes};
    *out=p;return true;
}
bool lie_qwen_q2_panel_plan_valid(const lie_qwen_q2_panel_plan *p) {
    lie_qwen_q2_panel_plan e;
    return p&&lie_qwen_q2_panel_plan_make(p->storage_type,p->m,p->logical_k,p->experts,&e)&&
      p->abi_version==e.abi_version&&p->physical_k==e.physical_k&&
      p->panel_rows==e.panel_rows&&p->panel_bytes==e.panel_bytes&&
      p->pack_grid==e.pack_grid&&p->pack_threads==e.pack_threads&&
      p->source_bytes==e.source_bytes&&p->mirror_bytes==e.mirror_bytes;
}

/* Q2 format/forward policy remains separate from common allocation/lifetime. */
enum { Q2_PANEL_LAYOUT_V1 = 1 };
typedef struct {
    lie_qwen_q2_panel_enqueue enqueue;
    void *context;
    const lie_qwen_q2_panel_source *source;
    const lie_qwen_q2_panel_plan *plan;
} q2_pack_context;
static lie_status pack(void *context,const lie_gpu_weight_mirror_source *source,
    void *mirror,void *stream,lie_error *error) {
    const q2_pack_context *c=context;
    (void)source;
    return c->enqueue(c->context,c->source,mirror,c->plan,stream,error);
}
static void publish(const lie_gpu_weight_mirror_view *v,
    const lie_qwen_q2_panel_plan *p,lie_qwen_q2_panel_view *out) {
    *out=(lie_qwen_q2_panel_view){v->source,v->mirror,*p,v->generation};
}
lie_status lie_qwen_q2_panel_owner_open(lie_gpu_resources *parent,
    lie_gpu_resources **child,const lie_qwen_q2_panel_options *q,
    lie_qwen_q2_panel_owner **out,lie_error *e) {
    if(!q||q->slots>LIE_QWEN_Q2_PANEL_MAX_SLOTS)
        return fail(e,LIE_INVALID,"Invalid Q2 panel owner options");
    return lie_gpu_weight_mirror_owner_open(parent,child,q,out,e);
}
lie_status lie_qwen_q2_panel_prepare(lie_qwen_q2_panel_owner *o,uint32_t slot,
    const lie_qwen_q2_panel_source *s,lie_qwen_q2_panel_enqueue enqueue,void *ctx,
    lie_qwen_q2_panel_view *out,lie_error *e) {
    lie_qwen_q2_panel_info info;
    lie_status rc=lie_gpu_weight_mirror_inspect(o,&info,e);
    if(rc)return rc;
    if(info.failed||info.closing)
        return fail(e,LIE_BACKEND_FAILED,"Q2 panel owner cannot accept work");
    if(info.sealed||!s||!enqueue||!out||slot>=info.slots||s->generation!=info.generation)
        return fail(e,LIE_INVALID,"Invalid or sealed Q2 panel preparation");
    lie_qwen_q2_panel_plan plan;
    if(!lie_qwen_q2_panel_plan_make(s->storage_type,s->m,s->k,s->experts,&plan))
        return fail(e,LIE_UNSUPPORTED,"Q2 panel source shape is unsupported");
    if(s->source_bytes<plan.source_bytes)
        return fail(e,LIE_INVALID,"Invalid Q2 panel source span");
    const lie_gpu_weight_mirror_source source={s->source,s->source_bytes,
        plan.mirror_bytes,s->generation,Q2_PANEL_LAYOUT_V1,4};
    q2_pack_context context={enqueue,ctx,s,&plan};
    lie_gpu_weight_mirror_view v;
    rc=lie_gpu_weight_mirror_prepare(o,slot,&source,pack,&context,&v,e);
    if(!rc)publish(&v,&plan,out);
    return rc;
}
lie_status lie_qwen_q2_panel_seal(lie_qwen_q2_panel_owner *o,lie_error *e) {
    return lie_gpu_weight_mirror_seal(o,e);
}
lie_status lie_qwen_q2_panel_acquire(lie_qwen_q2_panel_owner *o,
    lie_qwen_q2_panel_borrow *b,lie_error *e) {
    return lie_gpu_weight_mirror_acquire(o,b,e);
}
lie_status lie_qwen_q2_panel_drop(lie_qwen_q2_panel_owner *o,
    lie_qwen_q2_panel_borrow *b,lie_error *e) {
    return lie_gpu_weight_mirror_drop(o,b,e);
}
lie_status lie_qwen_q2_panel_lookup(lie_qwen_q2_panel_owner *o,
    const lie_qwen_q2_panel_borrow *b,uint32_t slot,const void *source,
    const lie_qwen_routed_request *r,uint32_t rows,bool ordinary,bool target,
    lie_qwen_q2_panel_view *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing Q2 panel view");
    lie_gpu_weight_mirror_view v;
    lie_status rc=lie_gpu_weight_mirror_lookup(o,b,slot,source,&v,e);
    if(rc)return rc;
    if(!target||!ordinary||rows!=2048||!lie_qwen_routed_q2_down_diagnostic_eligible(r))
        return fail(e,LIE_UNSUPPORTED,"Q2 panel view is unavailable for this forward");
    lie_qwen_q2_panel_plan plan;
    if(v.layout!=Q2_PANEL_LAYOUT_V1||
       !lie_qwen_q2_panel_plan_make(LIE_GGUF_Q2_K,2560,640,512,&plan)||
       v.mirror_bytes!=plan.mirror_bytes)
        return fail(e,LIE_INVALID,"Q2 panel layout identity differs");
    publish(&v,&plan,out);return LIE_OK;
}
lie_status lie_qwen_q2_panel_inspect(lie_qwen_q2_panel_owner *o,
    lie_qwen_q2_panel_info *out,lie_error *e) {
    return lie_gpu_weight_mirror_inspect(o,out,e);
}
lie_status lie_qwen_q2_panel_close(lie_qwen_q2_panel_owner **o,lie_error *e) {
    return lie_gpu_weight_mirror_close(o,e);
}
