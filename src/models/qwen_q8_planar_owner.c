/* SPDX-License-Identifier: MIT */
#include "lie/qwen_q8_planar_owner.h"
#include <stdio.h>
static lie_status fail(lie_status status,lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof e->message,"%s",message);
    return status;
}
lie_status lie_qwen_q8_planar_prepare(lie_gpu_resources *resources,
    const lie_qwen_dense_request *r,const void *source,size_t source_bytes,
    size_t budget,lie_qwen_q8_planar_enqueue enqueue,void *context,
    lie_qwen_q8_planar_binding *out,lie_error *e) {
    if(!resources||!r||!source||!enqueue||!out||out->source||out->mirror)
        return fail(LIE_INVALID,e,"Invalid planar model preparation binding");
    lie_qwen_q8_planar_plan p;
    if(!lie_qwen_q8_planar_plan_make(r->m,r->k,SIZE_MAX,&p)||
       !lie_qwen_q8_planar_vocabulary_eligible(r,&p))
        return fail(LIE_UNSUPPORTED,e,"Planar vocabulary shape is unsupported");
    if(p.mirror_bytes>budget)
        return fail(LIE_RESOURCE_LIMIT,e,"Planar vocabulary budget is insufficient");
    if(source_bytes<p.source_bytes||(uintptr_t)source%2||
       (uintptr_t)source>UINTPTR_MAX-source_bytes)
        return fail(LIE_INVALID,e,"Invalid planar source span");
    lie_gpu_resource_info info;
    lie_status rc=lie_gpu_resources_inspect(resources,&info,e);
    if(rc!=LIE_OK)return rc;
    if(info.failed||info.closing)
        return fail(LIE_BACKEND_FAILED,e,"Planar resource owner is unavailable");
    const lie_gpu_resource_request allocation={LIE_GPU_DEVICE,p.mirror_bytes,0,100,false};
    void *mirror=NULL;
    rc=lie_gpu_resources_take(resources,&allocation,&mirror,e);
    if(rc!=LIE_OK)return rc;
    rc=enqueue(context,source,source_bytes,mirror,p.mirror_bytes,&p,info.stream,e);
    if(rc!=LIE_OK)return rc;
    rc=lie_gpu_resources_synchronize(resources,e);
    if(rc!=LIE_OK)return rc;
    const lie_qwen_q8_planar_binding ready={source,mirror,p};
    *out=ready;return LIE_OK;
}
bool lie_qwen_q8_planar_binding_matches(const lie_qwen_q8_planar_binding *b,
    const void *source,const lie_qwen_dense_request *r,bool ordinary_decode) {
    return ordinary_decode&&b&&source&&b->source==source&&b->mirror&&
      lie_qwen_q8_planar_vocabulary_eligible(r,&b->plan);
}
