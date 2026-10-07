/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original PyTorch9186a08b2c Indexing.cu index_select admission/control.
 * BSD3 notice: third_party/pytorch-9186a08b2c-logprobs/LICENSE. */
#include "lie/cuda_logprob_rows.h"
#include <limits.h>
#include <stdio.h>
static lie_status fail(lie_error *e,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID;}
lie_status lie_cuda_logprob_rows_plan(const lie_cuda_logprob_rows_args *a,lie_cuda_logprob_rows_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->source_rows || a->source_rows>65535 ||
       !a->rows || a->rows>16 || !a->columns || !a->multiprocessors || a->multiprocessors>UINT32_MAX/8)
        return fail(e,"Unsupported original BF16 small-index-select shape or ABI");
    uint64_t source=(uint64_t)a->source_rows*a->columns,result=(uint64_t)a->rows*a->columns;
    if(source>=INT32_MAX || result>=INT32_MAX)return fail(e,"Original BF16 index-select requires32-bit tensor index math");
    uint32_t threads=a->columns<128?a->columns:128,blocks=(a->columns-1)/128+1,cap=a->multiprocessors*8;
    if(blocks>cap)blocks=cap;
    *out=(lie_cuda_logprob_rows_sizes){a->source_rows,a->rows,a->columns,a->multiprocessors,a->columns==1?1u:2u,threads,blocks,source*2,(uint64_t)a->rows*8,result*2};
    return LIE_OK;
}
static int span(lie_cuda_span s,uint64_t n,uint32_t alignment) {
    uintptr_t at=(uintptr_t)s.data;return at && !(at%alignment) && n<=s.bytes && n<=SIZE_MAX && n<=UINTPTR_MAX-at;
}
lie_status lie_cuda_logprob_rows_validate(const lie_cuda_logprob_rows_args *a,lie_cuda_logprob_rows_sizes *out,lie_error *e) {
    if(!a || !out || !a->stream)return fail(e,"Invalid original BF16 index-select queue");
    lie_cuda_logprob_rows_sizes z;lie_status r=lie_cuda_logprob_rows_plan(a,&z,e);if(r!=LIE_OK)return r;
    const lie_cuda_span loans[]={a->input,a->indices,a->output,a->guard};const uint64_t bytes[]={z.input_bytes,z.index_bytes,z.output_bytes,4};
    const uint32_t alignments[]={2,8,2,4};
    for(uint32_t i=0;i<4;++i)if(!span(loans[i],bytes[i],alignments[i]))return fail(e,"Invalid original BF16 index-select loan");
    for(uint32_t i=0;i<4;++i)for(uint32_t j=i+1;j<4;++j) {
        uintptr_t x=(uintptr_t)loans[i].data,y=(uintptr_t)loans[j].data;
        if(x<=y?y-x<bytes[i]:x-y<bytes[j])return fail(e,"Overlapping original BF16 index-select loans");
    }
    *out=z;return LIE_OK;
}
