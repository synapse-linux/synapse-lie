# SPDX-License-Identifier: MIT
"""Extract the existing C17 mirror lifetime, preserving the Q2 policy API."""
from pathlib import Path
H=Path(__file__).resolve().parent; R=H.parents[2]
p=H/'parent/src/models/qwen_q2_panel_owner.c'
old=p.read_text()
s=old.replace('#include "lie/qwen_q2_panel_owner.h"','#include "lie/gpu_weight_mirror_owner.h"').replace('#include "lie/qwen_matrix.h"\n','')
start=s.index('bool lie_qwen_q2_panel_plan_make('); end=s.index('static lie_status enter(',start)
plans=s[start:end];s=s[:start]+s[end:]
s=s.replace('    size_t source_extent;\n','')
s=s.replace('lie_qwen_q2_panel','lie_gpu_weight_mirror').replace('LIE_QWEN_Q2_PANEL','LIE_GPU_WEIGHT_MIRROR').replace('Q2 panel','Weight mirror').replace('Q2 panels','Weight mirrors')
s=s.replace('static bool span(const void *p,size_t bytes) {\n    const uintptr_t a=(uintptr_t)p;\n    return a&&!(a&3)&&bytes&&a<=UINTPTR_MAX-bytes;\n}', 'static bool span(const void *p,size_t bytes,uint32_t alignment) {\n    const uintptr_t a=(uintptr_t)p;\n    return a&&alignment>=4&&!(alignment&(alignment-1))&&!(a&(alignment-1))&&\n        bytes&&a<=UINTPTR_MAX-bytes;\n}')
a=s.index('    lie_gpu_weight_mirror_plan plan;'); b=s.index('    rc=lie_gpu_resources_validate_span',a)
s=s[:a]+'''    if(!s->layout||!s->mirror_bytes||
       !span(s->source,s->source_bytes,s->alignment)) {
        rc=fail(e,LIE_INVALID,"Invalid weight mirror source descriptor");goto done;
    }
'''+s[b:]
s=s.replace('entry->source_extent!=s->source_bytes', '''entry->view.source_bytes!=s->source_bytes||
           entry->view.mirror_bytes!=s->mirror_bytes||entry->view.layout!=s->layout||
           entry->view.alignment!=s->alignment''')
s=s.replace('plan.mirror_bytes','s->mirror_bytes').replace('!span(mirror,s->mirror_bytes)','!span(mirror,s->mirror_bytes,s->alignment)')
s=s.replace('pack(ctx,s,mirror,&plan,info.stream,e)','pack(ctx,s,mirror,info.stream,e)')
s=s.replace('    entry->view=(lie_gpu_weight_mirror_view){s->source,mirror,plan,s->generation};\n    entry->source_extent=s->source_bytes;', '''    entry->view=(lie_gpu_weight_mirror_view){.source=s->source,.mirror=mirror,
        .source_bytes=s->source_bytes,.mirror_bytes=s->mirror_bytes,
        .generation=s->generation,.layout=s->layout,.alignment=s->alignment};''')
s=s.replace('    const lie_qwen_routed_request *r,uint32_t rows,bool ordinary,bool target,\n','')
s=s.replace('    if(!target||!ordinary||rows!=2048||\n       !lie_qwen_routed_q2_down_diagnostic_eligible(r)||\n       !o->slots[slot].view.mirror) {','    if(!o->slots[slot].view.mirror) {')
assert 'qwen' not in s and 'plan.' not in s and 'source_extent' not in s
(R/'src/gpu_weight_mirror_owner.c').write_text(s)
p=R/'include/lie/qwen_q2_panel_owner.h';s=p.read_text()
s=s.replace('#include "lie/gpu_resources.h"','#include "lie/gpu_weight_mirror_owner.h"')
a=s.index('typedef struct lie_qwen_q2_panel_owner');b=s.index('typedef struct {\n    const void *source;',a)
s=s[:a]+'''typedef lie_gpu_weight_mirror_owner lie_qwen_q2_panel_owner;
typedef lie_gpu_weight_mirror_options lie_qwen_q2_panel_options;
'''+s[b:]
a=s.index('typedef struct {\n    uint64_t generation, ticket;');b=s.index('typedef lie_status (*lie_qwen_q2_panel_enqueue)',a)
s=s[:a]+'''typedef lie_gpu_weight_mirror_borrow lie_qwen_q2_panel_borrow;
typedef lie_gpu_weight_mirror_info lie_qwen_q2_panel_info;
'''+s[b:];p.write_text(s)
wrapper='''/* SPDX-License-Identifier: MIT */
#include "lie/qwen_q2_panel_owner.h"
#include "lie/qwen_matrix.h"
#include <stdio.h>
static lie_status fail(lie_error *e,lie_status rc,const char *message) {
    if(e)snprintf(e->message,sizeof e->message,"%s",message);
    return rc;
}
'''+plans+'''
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
'''
(R/'src/models/qwen_q2_panel_owner.c').write_text(wrapper)
for filename in ('tools/qualification/q2_panel_owner/CMakeLists.txt','tools/qualification/q2_panel_model/CMakeLists.txt'):
 p=R/filename;s=p.read_text();anchor='    "${LIE_ROOT}/src/models/qwen_q2_panel_owner.c"'
 assert s.count(anchor)==1;s=s.replace(anchor,anchor+'\n    "${LIE_ROOT}/src/gpu_weight_mirror_owner.c"');p.write_text(s)
p=R/'cmake/qwen-matrix.cmake';s=p.read_text();anchor='list(APPEND LIE_QWEN_DENSE_POLICY_SOURCES src/models/qwen_q2_panel_owner.c)'
assert s.count(anchor)==1
s=s.replace(anchor,'''list(APPEND LIE_QWEN_DENSE_POLICY_SOURCES src/gpu_weight_mirror_owner.c)
list(APPEND LIE_QWEN_MATRIX_CONTRACT_FILES include/lie/gpu_weight_mirror_owner.h)
list(APPEND LIE_QWEN_DISPATCH_RECEIPT_FILES
  src/gpu_weight_mirror_owner.c include/lie/gpu_weight_mirror_owner.h)
'''+anchor);p.write_text(s)
