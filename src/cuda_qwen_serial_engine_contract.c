/* SPDX-License-Identifier: MIT */
/* Metadata-only known C17 original serial startup/request envelope. */
#include "cuda_qwen_serial_internal.h"
#include <stdio.h>
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static int span(const void *p,uint64_t n,size_t a) {uintptr_t x=(uintptr_t)p;return x && !(x%a) && n<=SIZE_MAX && n<=UINTPTR_MAX-x;}
static int overlap(const void *a,uint64_t n,const void *b,uint64_t m) {if(!a || !b || !n || !m)return 0;uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return x<=y?y-x<n:x-y<m;}
static int add(uint64_t *n,uint64_t v) {if(v>UINT64_MAX-*n)return 0;*n+=v;return 1;}
lie_status lie_cuda_qwen_serial_engine_plan(const lie_qwen_model_weights *host,const lie_cuda_qwen_serial_engine_options *o,
    const lie_cuda_qwen_serial_cache_markers *m,uint32_t twin,lie_cuda_qwen_serial_engine_sizes *out,lie_error *e) {
    if(!host || !span(o,sizeof(*o),_Alignof(lie_cuda_qwen_serial_engine_options)) || o->abi_version!=1 || o->struct_bytes!=sizeof(*o) ||
       o->graphs>1 || twin>1 || !span(out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_engine_sizes)) || overlap(o,sizeof(*o),out,sizeof(*out)) ||
       o->request.abi_version!=1 || o->request.struct_bytes!=sizeof(o->request) || !o->request.maximum_tokens ||
       o->request.maximum_tokens>o->serial.resources.capacity || o->request.maximum_tokens>UINT32_MAX-16 ||
       o->request.maximum_points>o->serial.resources.capacity || !(o->request.confidence>=0 && o->request.confidence<=1))
        return fail(e,LIE_INVALID,"Invalid original engine metadata envelope");
    lie_cuda_qwen_serial_cache_markers empty={1,sizeof(empty),0,0,NULL,NULL};if(!m)m=&empty;
    const lie_qwen_mlx_config *c=lie_qwen_model_weights_config(host);
    if(!c || overlap(c,sizeof(*c),out,sizeof(*out)))return fail(e,LIE_INVALID,"Original engine envelope aliases model geometry");
    if(!span(m,sizeof(*m),_Alignof(lie_cuda_qwen_serial_cache_markers)) || overlap(m,sizeof(*m),out,sizeof(*out)) ||
       (m->opener_count && overlap(m->openers,(uint64_t)m->opener_count*4,out,sizeof(*out))) ||
       (m->assistant_count && overlap(m->assistant,(uint64_t)m->assistant_count*4,out,sizeof(*out))))
        return fail(e,LIE_INVALID,"Original engine marker metadata aliases its envelope");
    lie_cuda_qwen_serial_engine_sizes s={.include_twin=twin,.runtime_sdk_bytes_unknown=1};
    s.own_metadata_bytes=sizeof(lie_cuda_qwen_serial_engine)+((uint64_t)m->opener_count+m->assistant_count)*4;
    if(s.own_metadata_bytes>=o->serial.resources.metadata_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Original engine facade exceeds metadata envelope");
    lie_cuda_qwen_serial_options serial=o->serial;serial.resources.metadata_budget_bytes-=s.own_metadata_bytes;
    lie_status r=lie_cuda_qwen_serial_plan(host,&serial,0,&s.model,e);if(r!=LIE_OK)return r;
    r=lie_cuda_qwen_serial_cache_plan(host,&serial,m,&s.cache,e);if(r!=LIE_OK)return r;
    if(twin) {r=lie_cuda_qwen_serial_plan(host,&serial,1,&s.twin,e);if(r!=LIE_OK)return r;
        s.fallback_metadata_bytes=sizeof(lie_cuda_qwen_serial_fallback)+(uint64_t)serial.resources.capacity*4;}
    s.request_metadata_bytes=sizeof(lie_cuda_qwen_serial_request)+(uint64_t)o->request.maximum_points*8+(uint64_t)serial.resources.capacity*4;
    if(o->graphs) {
        lie_cuda_qwen_serial_graph_layout g;
        /* Original Engine reserves max(8,depth+1) graph rows; startup warms
         * only depth+1. Charge the table actually created by graphs_enable. */
        r=lie_cuda_qwen_serial_graph_plan(serial.resources.capacity,s.model.resources.max_rows,s.model.resources.buffers.present[LIE_QWB_DRAFT],&g,e);
        if(r!=LIE_OK)return r;
        s.graph_metadata_bytes=g.metadata_bytes;
    }
    s.known_device_envelope_bytes=s.model.device_bytes;s.known_pinned_envelope_bytes=s.model.pinned_bytes;s.known_metadata_envelope_bytes=s.model.metadata_bytes;
    if(!add(&s.known_device_envelope_bytes,s.twin.device_bytes) || !add(&s.known_device_envelope_bytes,s.cache.kept_peak_device_bytes) ||
       !add(&s.known_pinned_envelope_bytes,s.twin.pinned_bytes) || !add(&s.known_metadata_envelope_bytes,s.twin.metadata_bytes) ||
       !add(&s.known_metadata_envelope_bytes,s.own_metadata_bytes) || !add(&s.known_metadata_envelope_bytes,s.request_metadata_bytes) ||
       !add(&s.known_metadata_envelope_bytes,s.fallback_metadata_bytes) ||
       !add(&s.known_metadata_envelope_bytes,s.cache.metadata_bytes) || !add(&s.known_metadata_envelope_bytes,s.cache.kept_peak_metadata_bytes) ||
       !add(&s.known_metadata_envelope_bytes,s.graph_metadata_bytes) || s.known_device_envelope_bytes>o->serial.resources.device_budget_bytes ||
       s.known_pinned_envelope_bytes>o->serial.resources.pinned_budget_bytes || s.known_metadata_envelope_bytes>o->serial.resources.metadata_budget_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Original model/twin/cache/request known envelope exceeds family ceilings");
    *out=s;return LIE_OK;
}
