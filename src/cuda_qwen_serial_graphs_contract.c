/* SPDX-License-Identifier: MIT */
/* Finite key admission for the unchanged TensorFold v0.6.1 serial graphs. */
#include "cuda_qwen_serial_graphs_internal.h"
#include <limits.h>
#include <stdio.h>
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static int destination(const void *p,size_t n,size_t align) {
    uintptr_t at=(uintptr_t)p;return at && !(at%align) && n<=UINTPTR_MAX-at;
}
lie_status lie_cuda_qwen_serial_graph_bucket(uint32_t capacity,uint32_t end,uint32_t *out,lie_error *e) {
    if(!capacity || capacity>INT32_MAX || !end || end>capacity || !destination(out,sizeof(*out),_Alignof(uint32_t)))
        return fail(e,LIE_INVALID,"Invalid original serial graph context bucket");
    uint64_t bucket=8192;while(bucket<end)bucket*=2;
    *out=bucket>capacity?capacity:(uint32_t)bucket;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_graph_plan(uint32_t capacity,uint32_t max_rows,uint32_t mtp,
    lie_cuda_qwen_serial_graph_layout *out,lie_error *e) {
    if(!capacity || capacity>INT32_MAX || !max_rows || max_rows>16 || max_rows>capacity || mtp>1 ||
       !destination(out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_graph_layout)))
        return fail(e,LIE_INVALID,"Invalid original serial graph key admission");
    uint32_t buckets=1;for(uint64_t bound=8192;bound<capacity;bound*=2)++buckets;
    uint32_t entries=buckets*max_rows*(2+mtp);
    uint64_t metadata=sizeof(lie_qser_graphs)+(uint64_t)entries*sizeof(lie_qser_graph_entry)+lie_cuda_graph_context_storage();
    if(metadata>SIZE_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original serial graph key table exceeds HOST address space");
    *out=(lie_cuda_qwen_serial_graph_layout){capacity,max_rows,mtp,buckets,entries,metadata};return LIE_OK;
}
