/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original NVIDIA setReduceConfig<arg_t,scalar_t,4> contiguous specialization
 * at PyTorch9186a08b2c. BSD3 notice remains in the recorded source capsule. */
#include "cuda_reduce_geometry.h"
#include <limits.h>
#include <stdio.h>
static uint32_t minimum(uint32_t a,uint32_t b) {return a<b?a:b;}
static uint32_t maximum(uint32_t a,uint32_t b) {return a>b?a:b;}
static uint32_t div_up(uint32_t a,uint32_t b) {return a/b+(a%b!=0);}
static uint32_t last_pow2(uint32_t n) {
    n|=n>>1;n|=n>>2;n|=n>>4;n|=n>>8;n|=n>>16;return maximum(1,n-(n>>1));
}
static lie_status fail(lie_error *e,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID;}
lie_status lie_cuda_reduce_calculators_plan(uint32_t rows,uint32_t columns,uint32_t input_bytes,uint32_t output_bytes,
    lie_cuda_reduce_calculators *out,lie_error *e) {
    if(!out || !rows || rows>65535 || !columns ||
       (input_bytes!=2 && input_bytes!=4 && input_bytes!=8) ||
       (output_bytes!=4 && output_bytes!=8) ||
       (uint64_t)rows*columns*input_bytes>(uint64_t)INT32_MAX+input_bytes-1u)
        return fail(e,"Invalid CUDA reduction byte-offset shape");
    lie_cuda_reduce_calculators z={columns==1?0:1,rows==1 && columns!=1?0:1,
        input_bytes,output_bytes,(uint64_t)columns*input_bytes};
    *out=z;return LIE_OK;
}
lie_status lie_cuda_reduce_geometry_plan(uint32_t rows,uint32_t columns,uint32_t scalar_bytes,uint32_t arg_bytes,
    const lie_cuda_row_reduce_device *device,lie_cuda_reduce_geometry *out,lie_error *e) {
    if(!out || !device || !rows || rows>65535 || !columns ||
       (scalar_bytes!=2 && scalar_bytes!=4 && scalar_bytes!=8) ||
       (arg_bytes!=4 && arg_bytes!=8 && arg_bytes!=16) ||
       !device->multiprocessors || !device->max_threads_per_multiprocessor ||
       (uint64_t)rows*columns*scalar_bytes>(uint64_t)INT32_MAX+scalar_bytes-1u)
        return fail(e,"Invalid contiguous CUDA reduction shape or device");
    lie_cuda_reduce_geometry z={0};lie_cuda_row_reduce_config *c=&z.config;
    c->rows=rows;c->columns=columns;c->step_input=c->step_output=c->ctas_per_output=1;
    /* Original TensorIterator singleton coalescing and aligned input vectors. */
    uint32_t fastest=columns!=1,dim0=fastest?columns:rows,dim1=fastest?rows:1;
    c->output_vec_size=1;
    if(fastest && dim0>=128) {c->vectorize_input=1;dim0/=4;}
    else if(!fastest) {
        c->output_vec_size=4;while(rows%c->output_vec_size)c->output_vec_size/=2;
        dim0/=c->output_vec_size;
    }
    uint32_t max_threads=512/c->output_vec_size;
    uint32_t dim0_pow2=dim0<max_threads?last_pow2(dim0):max_threads;
    uint32_t dim1_pow2=dim1<max_threads?last_pow2(dim1):max_threads;
    c->block_width=minimum(dim0_pow2,32);c->block_height=minimum(dim1_pow2,max_threads/c->block_width);
    c->block_width=minimum(dim0_pow2,max_threads/c->block_height);c->num_threads=c->block_width*c->block_height;
    if(fastest) {c->input_mult[0]=c->step_input;c->step_input*=c->block_width;}
    else {c->output_mult[0]=c->step_output;c->step_output*=c->block_width;}
    if(div_up(columns,c->step_input)>=minimum(c->block_height*16,256)) {
        c->input_mult[1]=c->step_input;c->step_input*=c->block_height;
    } else {c->output_mult[1]=c->step_output;c->step_output*=c->block_height;}
    uint64_t target=(uint64_t)device->multiprocessors*(device->max_threads_per_multiprocessor/c->num_threads);
    if(!target || target>INT32_MAX)return fail(e,"Invalid CUDA reduction occupancy attributes");
    c->grid_x=div_up(rows/c->output_vec_size,c->step_output);
    uint32_t values=div_up(columns,c->step_input);
    if(c->input_mult[1] && values>=256 && c->grid_x<=target) {
        c->ctas_per_output=maximum(minimum(div_up((uint32_t)target,c->grid_x),div_up(values,16)),div_up(values,256));
        if(c->ctas_per_output>1) {c->input_mult[2]=c->step_input;c->step_input*=c->ctas_per_output;}
    }
    if(c->input_mult[1] || (c->input_mult[0] && c->block_width>32))
        z.shared_bytes=arg_bytes*c->num_threads*c->output_vec_size;
    if(c->input_mult[2]) {
        z.global_bytes=(uint64_t)arg_bytes*rows*c->ctas_per_output;
        if(!c->input_mult[0])z.global_bytes*=c->block_width*c->output_vec_size;
        z.semaphore_bytes=(uint64_t)c->grid_x*4;
    }
    *out=z;return LIE_OK;
}
