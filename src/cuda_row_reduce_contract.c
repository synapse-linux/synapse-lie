/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Contiguous F32 specialization of PyTorch Reduce.cuh at
 * 9186a08b2c12b534aa935ca92e3f94834939c06a. Original BSD-3-Clause notice:
 * third_party/pytorch-9186a08b2c-candidates/LICENSE. */
#include "lie/cuda_row_reduce.h"
#include <limits.h>
#include <stdio.h>

static lie_status fail(lie_error *e, const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return LIE_INVALID;
}
static uint32_t minimum(uint32_t a,uint32_t b) {return a<b?a:b;}
static uint32_t maximum(uint32_t a,uint32_t b) {return a>b?a:b;}
static uint32_t div_up(uint32_t a,uint32_t b) {return a/b+(a%b!=0);}
static uint32_t last_pow2(uint32_t n) {
    n|=n>>1;n|=n>>2;n|=n>>4;n|=n>>8;n|=n>>16;
    return maximum(1,n-(n>>1));
}
static uint64_t aligned(uint64_t n) {return (n+15u)&~UINT64_C(15);}

lie_status lie_cuda_row_reduce_plan(uint32_t rows,uint32_t columns,
    const lie_cuda_row_reduce_device *device,lie_cuda_row_reduce_sizes *out,lie_error *e) {
    if(!out || !device || !rows || rows>LIE_CUDA_ROW_REDUCE_MAX_ROWS || !columns ||
       !device->multiprocessors || !device->max_threads_per_multiprocessor ||
       (uint64_t)rows*columns*4>(uint64_t)INT32_MAX+3)
        return fail(e,"Invalid contiguous F32 CUDA row-reduction shape or device");
    lie_cuda_row_reduce_sizes z={0};
    lie_cuda_row_reduce_config *c=&z.config;
    c->rows=rows;c->columns=columns;c->step_input=1;c->step_output=1;c->ctas_per_output=1;
    /* TensorIterator coalesces a singleton reduced dimension into outputs.
     * With aligned contiguous input this selects output vectors 4/2/1. */
    uint32_t fastest=columns!=1,dim0=fastest?columns:rows,dim1=fastest?rows:1;
    c->output_vec_size=1;
    if(fastest && dim0>=128) {c->vectorize_input=1;dim0/=4;}
    else if(!fastest) {
        c->output_vec_size=4;
        while(rows%c->output_vec_size)c->output_vec_size/=2;
        dim0/=c->output_vec_size;
    }
    uint32_t max_threads=512/c->output_vec_size;
    uint32_t dim0_pow2=dim0<max_threads?last_pow2(dim0):max_threads;
    uint32_t dim1_pow2=dim1<max_threads?last_pow2(dim1):max_threads;
    c->block_width=minimum(dim0_pow2,32);
    c->block_height=minimum(dim1_pow2,max_threads/c->block_width);
    c->block_width=minimum(dim0_pow2,max_threads/c->block_height);
    c->num_threads=c->block_width*c->block_height;
    if(fastest) {c->input_mult[0]=c->step_input;c->step_input*=c->block_width;}
    else {c->output_mult[0]=c->step_output;c->step_output*=c->block_width;}
    uint32_t threshold=minimum(c->block_height*16,256);
    if(div_up(columns,c->step_input)>=threshold) {
        c->input_mult[1]=c->step_input;c->step_input*=c->block_height;
    } else {
        c->output_mult[1]=c->step_output;c->step_output*=c->block_height;
    }
    uint64_t target=(uint64_t)device->multiprocessors*
        (device->max_threads_per_multiprocessor/c->num_threads);
    if(!target || target>INT32_MAX)return fail(e,"Invalid CUDA reduction occupancy attributes");
    c->grid_x=div_up(rows/c->output_vec_size,c->step_output);
    uint32_t values=div_up(columns,c->step_input);
    if(c->input_mult[1] && values>=256 && c->grid_x<=target) {
        uint32_t ctas1=div_up((uint32_t)target,c->grid_x);
        uint32_t ctas2=div_up(values,16),ctas3=div_up(values,256);
        c->ctas_per_output=maximum(minimum(ctas1,ctas2),ctas3);
        if(c->ctas_per_output>1) {
            c->input_mult[2]=c->step_input;
            c->step_input*=c->ctas_per_output;
        }
    }
    z.input_bytes=(uint64_t)rows*columns*4;
    z.max_bytes=z.lse_bytes=(uint64_t)rows*4;z.index_bytes=(uint64_t)rows*8;
    if(c->input_mult[1] || c->block_width>32) {
        z.max_shared_bytes=c->num_threads*16;z.scalar_shared_bytes=c->num_threads*4;
    }
    if(c->input_mult[2]) {
        z.global_bytes=(uint64_t)16*rows*c->ctas_per_output;
        z.semaphore_bytes=(uint64_t)c->grid_x*4;
    }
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
