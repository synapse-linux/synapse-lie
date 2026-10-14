/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Selected IndexKernel.cu/TensorIterator vector geometry at9186a08b2c;
 * upstream notice: third_party/pytorch-9186a08b2c-candidates/LICENSE. */
#include "lie/cuda_index.h"
#include <limits.h>
#include <stdio.h>
static lie_status fail(lie_error *e,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID;}
lie_status lie_cuda_index_i64_plan(uint32_t columns,uint32_t elements,lie_cuda_index_sizes *out,lie_error *e) {
    if(!out || !columns || !elements || (uint64_t)columns*8>INT32_MAX || (uint64_t)elements*8>INT32_MAX)
        return fail(e,"Invalid original I64 vector indexing geometry");
    *out=(lie_cuda_index_sizes){columns,elements,128,4,(elements+511)/512,(uint64_t)columns*8,(uint64_t)elements*8,(uint64_t)elements*8};return LIE_OK;
}
lie_status lie_cuda_index_i64_validate(const lie_cuda_index_args *a,lie_cuda_index_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->stream)return fail(e,"Invalid CUDA I64 indexing ABI or queue");
    lie_cuda_index_sizes z;lie_status r=lie_cuda_index_i64_plan(a->columns,a->elements,&z,e);if(r!=LIE_OK)return r;
    const lie_cuda_span v[]={a->input,a->indices,a->output,a->guard};const uint64_t bytes[]={z.input_bytes,z.index_bytes,z.output_bytes,4};
    for(uint32_t i=0;i<4;++i) {
        uintptr_t at=(uintptr_t)v[i].data;
        if(!at || at%(i==3?4:8) || bytes[i]>v[i].bytes || bytes[i]>SIZE_MAX || bytes[i]>UINTPTR_MAX-at)return fail(e,"Invalid CUDA I64 indexing loan");
        for(uint32_t j=0;j<i;++j){uintptr_t other=(uintptr_t)v[j].data;if(at<other+bytes[j] && other<at+bytes[i])return fail(e,"CUDA I64 indexing loans overlap");}
    }
    *out=z;return LIE_OK;
}
