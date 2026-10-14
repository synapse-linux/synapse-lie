/* SPDX-License-Identifier: MIT */
/* Metadata-only admission for the original serial resources and C17 owner. */
#include "cuda_qwen_serial_internal.h"
#include <stdio.h>
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static int span(const void *p,size_t n,size_t a) {uintptr_t at=(uintptr_t)p;return at && !(at%a) && n<=UINTPTR_MAX-at;}
static int overlap(const void *a,size_t n,const void *b,size_t m) {uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return x<=y?y-x<n:x-y<m;}
static uint64_t flags(const lie_cuda_qwen_buffers_layout *b) {return ((uint64_t)(b->options.rows+16)*5*4+15)&~UINT64_C(15);}
lie_status lie_cuda_qwen_serial_plan(const lie_qwen_model_weights *host,const lie_cuda_qwen_serial_options *o,
    uint32_t twin,lie_cuda_qwen_serial_sizes *out,lie_error *e) {
    if(!span(o,sizeof(*o),_Alignof(lie_cuda_qwen_serial_options)) || !span(out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_sizes)) ||
       overlap(o,sizeof(*o),out,sizeof(*out)) || !host || o->abi_version!=1 || o->struct_bytes!=sizeof(*o) || o->prefetch>1 || twin>1)
        return fail(e,LIE_INVALID,"Invalid original serial controller admission");
    const lie_qwen_mlx_config *c=lie_qwen_model_weights_config(host);
    if(!c || overlap(c,sizeof(*c),out,sizeof(*out)) || c->ple_count>1 || c->heads!=24 || c->kv_heads!=2 || c->head_dim!=256 || c->index_heads!=4 ||
       c->index_dim!=128 || c->index_ratio!=4 || c->index_budget!=2048)
        return fail(e,LIE_UNSUPPORTED,"Unsupported original serial MLX text geometry");
    lie_cuda_qwen_serial_sizes s={.twin=twin};
    lie_status r=lie_cuda_qwen_serial_resources_plan(c,&o->resources,twin,&s.resources,e);if(r!=LIE_OK)return r;
    lie_cuda_qwen_buffers_group_layout buffers=s.resources.buffers;
    if(twin) {
        lie_cuda_qwen_buffers_group_options b={1,sizeof(b),1,s.resources.max_rows-1,o->resources.prefill_rows,o->resources.capacity,
            0,0,c->vocab,UINT64_MAX,UINT64_MAX,UINT64_MAX};
        r=lie_cuda_qwen_buffers_group_plan(c,&b,&buffers,e);if(r!=LIE_OK)return r;
    }
    s.max_rows=o->resources.prefill_rows>s.resources.max_rows?o->resources.prefill_rows:s.resources.max_rows;
    for(unsigned role=0;role<LIE_QWB_GROUP_COUNT;++role)if(buffers.present[role])s.controls_bytes+=LIE_QCOL_FLAGS*flags(buffers.roles+role);
    s.temporary_bytes=(uint64_t)o->resources.prefill_rows*((uint64_t)c->key_heads*128*8+(uint64_t)c->value_heads*128*4+(uint64_t)c->value_heads*8);
    uint64_t preparation=lie_cuda_hc_upmix_scratch_bytes();
    if(lie_cuda_hc_write_norm_scratch_bytes()>preparation)preparation=lie_cuda_hc_write_norm_scratch_bytes();
    if(!twin && s.temporary_bytes<preparation)s.temporary_bytes=preparation;
    s.device_bytes=s.resources.device_bytes+s.controls_bytes+s.temporary_bytes;
    s.pinned_bytes=s.resources.pinned_bytes+4;
    s.metadata_bytes=s.resources.metadata_bytes+sizeof(lie_cuda_qwen_serial)+(uint64_t)s.max_rows*4;
    if(!twin && buffers.present[LIE_QWB_DRAFT])s.metadata_bytes+=(uint64_t)s.max_rows*4;
    if(c->ple_count)s.metadata_bytes+=(uint64_t)s.max_rows*(c->ngram_size-1)*c->ngram_heads*2*8;
    if(s.device_bytes<s.resources.device_bytes || s.pinned_bytes<s.resources.pinned_bytes || s.metadata_bytes<s.resources.metadata_bytes ||
       s.device_bytes>SIZE_MAX || s.pinned_bytes>SIZE_MAX || s.metadata_bytes>SIZE_MAX ||
       s.device_bytes>o->resources.device_budget_bytes || s.pinned_bytes>o->resources.pinned_budget_bytes || s.metadata_bytes>o->resources.metadata_budget_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Original serial controller exceeds its entire admitted family envelope");
    *out=s;return LIE_OK;
}
