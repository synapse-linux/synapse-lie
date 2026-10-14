/* SPDX-License-Identifier: MIT */
/* TensorFold Engine/State/twin storage policy; see docs/CUDA-SERIAL-RESOURCES.md. */
#include "cuda_qwen_serial_resources_internal.h"
#include <limits.h>
#include <stdio.h>
#include <string.h>
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static int span(const void *p,size_t n,size_t alignment) {
    uintptr_t at=(uintptr_t)p;return at && !(at%alignment) && n<=UINTPTR_MAX-at;
}
static int overlap(const void *a,size_t n,const void *b,size_t m) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return x<=y?y-x<n:x-y<m;
}
lie_status lie_cuda_qwen_serial_resources_plan(const lie_qwen_mlx_config *c,const lie_cuda_qwen_serial_resource_options *o,
                                               uint32_t twin,lie_cuda_qwen_serial_resource_layout *out,lie_error *e) {
    if(!span(c,sizeof(*c),_Alignof(lie_qwen_mlx_config)) || !span(o,sizeof(*o),_Alignof(lie_cuda_qwen_serial_resource_options)) ||
       !span(out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_resource_layout)) || overlap(c,sizeof(*c),out,sizeof(*out)) ||
       overlap(o,sizeof(*o),out,sizeof(*out)) || o->abi_version!=1 || o->struct_bytes!=sizeof(*o) || twin>1 || o->depth>15 ||
       !o->prefill_rows || o->prefill_rows>65535 || !o->capacity || o->capacity>INT32_MAX)
        return fail(e,LIE_INVALID,"Invalid original serial resources admission");
    lie_cuda_qwen_serial_resource_layout l={.options=*o,.twin=twin,.max_rows=o->depth+1<8?8:o->depth+1};
    lie_cuda_qwen_slots_options s={1,sizeof(s),1,l.max_rows-1,o->prefill_rows,o->capacity,o->kv_bits,0,
                                   UINT64_MAX,UINT64_MAX,UINT64_MAX};
    lie_status r=lie_cuda_qwen_slots_state_plan(c,&s,&l.state,e);if(r!=LIE_OK)return r;
    if(!twin) {
        lie_cuda_qwen_buffers_group_options b={1,sizeof(b),1,l.max_rows-1,o->prefill_rows,o->capacity,c->mtp_layers!=0,0,c->vocab,
                                               UINT64_MAX,UINT64_MAX,UINT64_MAX};
        r=lie_cuda_qwen_buffers_group_plan(c,&b,&l.buffers,e);if(r!=LIE_OK)return r;
    }
    if(l.state.admitted_device_bytes>UINT64_MAX-l.buffers.device_allocation_bytes ||
       l.state.metadata_bytes>UINT64_MAX-l.buffers.metadata_bytes ||
       l.state.metadata_bytes+l.buffers.metadata_bytes>UINT64_MAX-sizeof(lie_cuda_qwen_serial_resources))
        return fail(e,LIE_RESOURCE_LIMIT,"Original serial resource accounting overflows");
    l.device_bytes=l.state.admitted_device_bytes+l.buffers.device_allocation_bytes;
    l.pinned_bytes=l.buffers.pinned_bytes;
    l.metadata_bytes=sizeof(lie_cuda_qwen_serial_resources)+l.state.metadata_bytes+l.buffers.metadata_bytes;
    if(l.device_bytes>SIZE_MAX || l.pinned_bytes>SIZE_MAX || l.metadata_bytes>SIZE_MAX ||
       l.device_bytes>o->device_budget_bytes || l.pinned_bytes>o->pinned_budget_bytes || l.metadata_bytes>o->metadata_budget_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Original serial resources exceed admitted budgets");
    *out=l;return LIE_OK;
}
