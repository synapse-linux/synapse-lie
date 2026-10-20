// SPDX-License-Identifier: MIT
// Copyright (c) 2023-2026 ggml authors; Gufo/Synapse adaptations.
// Same selected Q8 MMVQ dot and per-output wave reduction; specialize block
// geometry only. See the retained MIT notices in vector_math.hpp and provenance.
#include "lie/hip_qwen_q8_short.h"
#include "vector_math.hpp"
namespace lie::qwen_hip::q8_short {
using namespace vector_math;
template<unsigned Tokens,unsigned Waves>
__launch_bounds__(32*Waves,1)
__global__ void Q8ShortRowsKernel(const void *__restrict__ weights,
    const block_q8_1 *__restrict__ input,float *__restrict__ output,
    uint32_t k,uint32_t m,uint32_t input_stride) {
 const unsigned lane=threadIdx.x%32;
 const unsigned row=blockIdx.x*Waves+threadIdx.x/32;
 if(row>=m)return; // wave-uniform tail; there are no block-wide barriers
 constexpr unsigned vdr=VDR_Q8_0_Q8_1_MMVQ,qi=QI8_0;
 constexpr unsigned blocks_per_iter=vdr*32/qi;
 const unsigned blocks_per_row=k/QK8_0,row_offset=row*blocks_per_row;
 const unsigned kqs=vdr*(lane%(qi/vdr));
 float sum[Tokens]{};
 for(unsigned kbx=lane/(qi/vdr);kbx<blocks_per_row;kbx+=blocks_per_iter) {
#pragma unroll
  for(unsigned j=0;j<Tokens;++j)
   sum[j]+=vec_dot_q8_0_q8_1(weights,input+j*input_stride+kbx,row_offset+kbx,kqs);
 }
#pragma unroll
 for(unsigned j=0;j<Tokens;++j) {
  sum[j]=warp_reduce_sum<32>(sum[j]);
  if(lane==0)output[j*m+row]=sum[j];
 }
}
template<unsigned Tokens>void launch(const lie_qwen_q8_short_plan&p,const void*w,
    const void*x,float*y,hipStream_t stream) {
#define LIE_SHORT_WAVES(n) case n:hipLaunchKernelGGL((Q8ShortRowsKernel<Tokens,n>),dim3(p.grid_x),dim3(p.threads),0,stream,w,static_cast<const block_q8_1*>(x),y,p.k,p.m,p.input_stride);break
 switch(p.output_waves){LIE_SHORT_WAVES(2);LIE_SHORT_WAVES(4);LIE_SHORT_WAVES(8);}
#undef LIE_SHORT_WAVES
}
}
extern "C" bool lie_hip_qwen_q8_short(const void*w,const void*x,float*y,
    size_t m,size_t rows,size_t k,uint32_t waves,void*stream) {
 lie_qwen_q8_short_plan plan;
 if(!w||!x||!y||reinterpret_cast<uintptr_t>(w)%2||
    reinterpret_cast<uintptr_t>(x)%4||reinterpret_cast<uintptr_t>(y)%4||
    !lie_qwen_q8_short_plan_make(rows,m,k,waves,&plan))return false;
 using namespace lie::qwen_hip::q8_short;
 if(rows==2)launch<2>(plan,w,x,y,static_cast<hipStream_t>(stream));
 else launch<3>(plan,w,x,y,static_cast<hipStream_t>(stream));
 return true;
}
