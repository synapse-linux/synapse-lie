/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Raw-span facade for original ReduceOp. C17 supplies all shape/byte-offset
 * descriptors; only private numerical types and CUDA submission live here. */
#ifndef LIE_CUDA_REDUCE_LAUNCH_CUH
#define LIE_CUDA_REDUCE_LAUNCH_CUH
#include "cuda_reduce_geometry.h"
#include "reduce_pinned.cuh"
namespace lie_reduce_launch {
using namespace lie_reduce_pinned::at::native;
template<class Input,class Output,class Ops,class Identity> void launch(
    const lie_cuda_row_reduce_config &c,const lie_cuda_reduce_calculators &calc,
    const Input *input,Output *output,std::optional<char *> extra,void *global,int *counters,
    uint32_t shared,void *queue,const uint32_t *guard,const Ops &ops,Identity identity,int noutputs) {
    using R=ReduceOp<Input,Ops,uint32_t,Output>;
    ReduceConfig config(sizeof(typename R::arg_t),c.rows,c.columns);
    config.step_input=c.step_input;config.step_output=c.step_output;config.ctas_per_output=c.ctas_per_output;
    for(int i=0;i<3;++i)config.input_mult[i]=c.input_mult[i];
    for(int i=0;i<2;++i)config.output_mult[i]=c.output_mult[i];
    config.block_width=c.block_width;config.block_height=c.block_height;config.num_threads=c.num_threads;
    config.vectorize_input=c.vectorize_input;config.output_vec_size=c.output_vec_size;
    int64_t reduced_size[]={c.columns},outer_size[]={c.rows};
    int64_t reduced_stride[]={int64_t(calc.input_stride_bytes)},output_stride[]={int64_t(calc.output_stride_bytes)};
    int64_t input_row_stride[]={int64_t(calc.input_row_stride_bytes)};
    const int64_t *input_strides[]={reduced_stride},*output_strides[]={output_stride,input_row_stride};
    typename R::InputCalculator input_calc(calc.input_dims,reduced_size,input_strides);
    typename R::OutputCalculator output_calc(calc.output_dims,outer_size,output_strides);
    R reduction(ops,config,input_calc,output_calc,input,(char *)output,extra,
        nullptr,global,counters,identity,noutputs,0);
    reduction.accumulate=false;reduction.final_output=true;
    dim3 grid(c.grid_x,c.ctas_per_output),block(c.block_width,c.block_height);
    cudaStream_t stream=(cudaStream_t)queue;
    if(c.output_vec_size==4)reduce_kernel<128,4,R><<<grid,block,shared,stream>>>(guard,reduction);
    else if(c.output_vec_size==2)reduce_kernel<256,2,R><<<grid,block,shared,stream>>>(guard,reduction);
    else reduce_kernel<512,1,R><<<grid,block,shared,stream>>>(guard,reduction);
}
}
#endif
