/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Contiguous F32 specialization of PyTorch Reduce.cuh at
 * 9186a08b2c12b534aa935ca92e3f94834939c06a. Original BSD-3-Clause notice:
 * third_party/pytorch-9186a08b2c-candidates/LICENSE. */
#include "lie/cuda_row_reduce.h"
#include "cuda_reduce_geometry.h"
#include <limits.h>
#include <stdio.h>

static lie_status fail(lie_error *e, const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return LIE_INVALID;
}
static uint64_t aligned(uint64_t n) {return (n+15u)&~UINT64_C(15);}

lie_status lie_cuda_row_reduce_plan(uint32_t rows,uint32_t columns,
    const lie_cuda_row_reduce_device *device,lie_cuda_row_reduce_sizes *out,lie_error *e) {
    if(!out || rows>LIE_CUDA_ROW_REDUCE_MAX_ROWS)
        return fail(e,"Invalid contiguous F32 CUDA row-reduction shape or device");
    lie_cuda_reduce_geometry g;
    lie_status r=lie_cuda_reduce_geometry_plan(rows,columns,4,16,device,&g,e);
    if(r!=LIE_OK)return r;
    lie_cuda_row_reduce_sizes z={0};z.config=g.config;
    z.input_bytes=(uint64_t)rows*columns*4;
    z.max_bytes=z.lse_bytes=(uint64_t)rows*4;z.index_bytes=(uint64_t)rows*8;
    z.max_shared_bytes=g.shared_bytes;z.scalar_shared_bytes=g.shared_bytes/4;
    z.global_bytes=g.global_bytes;z.semaphore_bytes=g.semaphore_bytes;
    z.abs_offset=aligned(z.max_bytes);
    z.mask_offset=aligned(z.abs_offset+z.max_bytes);
    z.exp_offset=aligned(z.mask_offset+rows);
    z.global_offset=aligned(z.exp_offset+z.input_bytes);
    z.semaphore_offset=aligned(z.global_offset+z.global_bytes);
    z.scratch_bytes=aligned(z.semaphore_offset+z.semaphore_bytes);
    *out=z;return LIE_OK;
}
static int valid_span(lie_cuda_span s,uint64_t n,uint32_t align) {
    uintptr_t p=(uintptr_t)s.data;
    return p && p%align==0 && n<=s.bytes && n<=SIZE_MAX && n<=UINTPTR_MAX-p;
}
lie_status lie_cuda_row_reduce_validate(const lie_cuda_row_reduce_args *a,
    lie_cuda_row_reduce_sizes *out,lie_error *e) {
    if(!a || !out || a->abi_version!=LIE_CUDA_ROW_REDUCE_ABI ||
       a->struct_bytes!=sizeof(*a) || !a->stream)
        return fail(e,"Invalid CUDA row-reduction ABI or stream");
    lie_cuda_row_reduce_sizes z;
    lie_status r=lie_cuda_row_reduce_plan(a->rows,a->columns,&a->device,&z,e);
    if(r!=LIE_OK)return r;
    lie_cuda_span spans[6]={a->input,a->scratch,a->maximum,a->first_index,a->logsumexp,a->guard};
    uint64_t bytes[6]={z.input_bytes,z.scratch_bytes,z.max_bytes,z.index_bytes,z.lse_bytes,4};
    uint32_t align[6]={16,16,4,8,4,4};
    for(uint32_t i=0;i<6;++i)if(!valid_span(spans[i],bytes[i],align[i]))
        return fail(e,"Invalid CUDA row-reduction loan");
    for(uint32_t i=0;i<6;++i)for(uint32_t j=i+1;j<6;++j) {
        uintptr_t x=(uintptr_t)spans[i].data,y=(uintptr_t)spans[j].data;
        if(x<y+bytes[j] && y<x+bytes[i])return fail(e,"Overlapping CUDA row-reduction loans");
    }
    *out=z;return LIE_OK;
}
