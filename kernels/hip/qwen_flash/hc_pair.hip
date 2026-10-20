// SPDX-License-Identifier: MIT
// Gufo contributors; Synapse adaptations. Derived from the pinned MIT
// HcDownF16VecKernel and retained Q2 HcScalarUpMixKernel. Preserve per-row
// arithmetic/reductions; share weight delivery across short verifier rows.
#include "lie/hip_qwen_hc_pair.h"
#include "scalar.hpp"
#include <hip/hip_runtime.h>
namespace lie::qwen_hip::hc_pair {
using scalar::WaveSum;
using scalar::SigmoidF;
template<unsigned Rows>
__global__ void HcPairDownKernel(const __half *weights,const float *input,
                                float *output) {
  constexpr unsigned K=10240, M=320, Waves=16;
  const unsigned lane=threadIdx.x%32, wave=threadIdx.x/32, row=blockIdx.x;
  const __half *wrow=weights+std::size_t(row)*K;
  float acc[Rows]{};
  for(unsigned i=threadIdx.x*4;i<K;i+=Waves*32*4) {
    const uint2 packed=*reinterpret_cast<const uint2*>(wrow+i);
    const __half2 a=__builtin_bit_cast(__half2,packed.x);
    const __half2 b=__builtin_bit_cast(__half2,packed.y);
    const float w[4]={__half2float(__low2half(a)),__half2float(__high2half(a)),
                     __half2float(__low2half(b)),__half2float(__high2half(b))};
#pragma unroll
    for(unsigned t=0;t<Rows;++t) {
      const float4 x=*reinterpret_cast<const float4*>(input+t*K+i);
      // The selected scalar fast-math ISA reassociates each group to
      // component order 3,1,2,0. Keep that measured tree explicitly. The
      // different SmallGemm<F16,8> route uses a different tree; do not borrow it.
      acc[t]=__fmaf_rn(w[3],x.w,acc[t]);
      acc[t]=__fmaf_rn(w[1],x.y,acc[t]);
      acc[t]=__fmaf_rn(w[2],x.z,acc[t]);
      acc[t]=__fmaf_rn(w[0],x.x,acc[t]);
    }
  }
  __shared__ float partial[Rows][Waves];
#pragma unroll
  for(unsigned t=0;t<Rows;++t) {
    const float value=WaveSum(acc[t]);
    if(lane==0)partial[t][wave]=value;
  }
  __syncthreads();
  if(wave==0) {
#pragma unroll
    for(unsigned t=0;t<Rows;++t) {
      const float total=WaveSum(lane<Waves?partial[t][lane]:0.0f);
      if(lane==0)output[t*M+row]=total;
    }
  }
}
template<unsigned Rows,bool Witness>
__global__ void HcPairUpMixKernel(const __half *weights,const float *low,
    const float *xn,const float *inject_w,float *mixed,float *inject,float *gates) {
  constexpr unsigned Hidden=2560, Rank=320, Streams=4, Waves=8, Parts=10;
  const unsigned lane=threadIdx.x&31, wave=threadIdx.x>>5;
  const unsigned h=blockIdx.x*Waves+wave;
  float acc[Rows][Streams]{};
#pragma unroll
  for(unsigned step=0;step<3;++step) {
    if(step==2&&lane>=16)continue;
    const unsigned i=step*128+lane*4;
    float4 x[Rows];
#pragma unroll
    for(unsigned t=0;t<Rows;++t)x[t]=*reinterpret_cast<const float4*>(low+t*Rank+i);
#pragma unroll
    for(unsigned s=0;s<Streams;++s) {
      const auto *row=weights+std::size_t(s*Hidden+h)*Rank;
      const uint2 packed=*reinterpret_cast<const uint2*>(row+i);
      const __half2 a=__builtin_bit_cast(__half2,packed.x);
      const __half2 b=__builtin_bit_cast(__half2,packed.y);
      const float w[4]={__half2float(__low2half(a)),__half2float(__high2half(a)),
                       __half2float(__low2half(b)),__half2float(__high2half(b))};
#pragma unroll
      for(unsigned t=0;t<Rows;++t) {
        acc[t][s]=__fmaf_rn(w[0],x[t].x,acc[t][s]);
        acc[t][s]=__fmaf_rn(w[1],x[t].y,acc[t][s]);
        acc[t][s]=__fmaf_rn(w[2],x[t].z,acc[t][s]);
        acc[t][s]=__fmaf_rn(w[3],x[t].w,acc[t][s]);
      }
    }
  }
#pragma unroll
  for(unsigned t=0;t<Rows;++t) {
#pragma unroll
    for(unsigned s=0;s<Streams;++s)acc[t][s]=WaveSum(acc[t][s]);
    if(lane==0) {
      float value=0;
#pragma unroll
      for(unsigned s=0;s<Streams;++s) {
        if constexpr(Witness)gates[t*Streams*Hidden+s*Hidden+h]=acc[t][s];
        value=__fmaf_rn(xn[t*Streams*Hidden+s*Hidden+h],SigmoidF(acc[t][s]),value);
      }
      mixed[t*Hidden+h]=value/static_cast<float>(Streams);
    }
  }
  // Uniform block exit: the ten injection owners retain the original slices.
  if(!inject_w||blockIdx.x>=Parts)return;
  const unsigned i=blockIdx.x*256+threadIdx.x;
  float x[Rows][Streams];
#pragma unroll
  for(unsigned t=0;t<Rows;++t)
#pragma unroll
    for(unsigned s=0;s<Streams;++s)x[t][s]=xn[t*Streams*Hidden+s*Hidden+i];
  __shared__ float partial[Rows][Streams][Waves];
#pragma unroll
  for(unsigned o=0;o<Streams;++o) {
    float dot[Rows]{};
#pragma unroll
    for(unsigned s=0;s<Streams;++s) {
      const float w=inject_w[(o*Streams+s)*Hidden+i];
#pragma unroll
      for(unsigned t=0;t<Rows;++t)dot[t]=__fmaf_rn(w,x[t][s],dot[t]);
    }
#pragma unroll
    for(unsigned t=0;t<Rows;++t) {
      const float total=WaveSum(dot[t]);
      if(lane==0)partial[t][o][wave]=total;
    }
  }
  __syncthreads();
  if(threadIdx.x<Streams) {
#pragma unroll
    for(unsigned t=0;t<Rows;++t) {
      float total=0;
#pragma unroll
      for(unsigned w=0;w<Waves;++w)total=__fadd_rn(total,partial[t][threadIdx.x][w]);
      inject[t*Streams*Parts+threadIdx.x*Parts+blockIdx.x]=total;
    }
  }
}
static bool aligned(const void *p,std::uintptr_t n) {
  return p&&reinterpret_cast<std::uintptr_t>(p)%n==0;
}
template<unsigned Rows>void up(const void *w,const float *lo,const float *xn,
    const float *iw,float *mixed,float *inject,float *gates,hipStream_t stream) {
  if(gates)hipLaunchKernelGGL((HcPairUpMixKernel<Rows,true>),dim3(320),dim3(256),0,
      stream,static_cast<const __half*>(w),lo,xn,iw,mixed,inject,gates);
  else hipLaunchKernelGGL((HcPairUpMixKernel<Rows,false>),dim3(320),dim3(256),0,
      stream,static_cast<const __half*>(w),lo,xn,iw,mixed,inject,nullptr);
}
}
extern "C" bool lie_hip_qwen_hc_pair_down(const void *w,const float *x,float *y,
    uint32_t rows,void *stream) {
  using namespace lie::qwen_hip::hc_pair;
  if(rows<2||rows>8||!aligned(w,8)||!aligned(x,16)||!aligned(y,4))return false;
#define LIE_HC_ROWS(N) case N: \
  hipLaunchKernelGGL((HcPairDownKernel<N>),dim3(320),dim3(512),0, \
      static_cast<hipStream_t>(stream),static_cast<const __half*>(w),x,y);break
  switch(rows) {
    LIE_HC_ROWS(2);LIE_HC_ROWS(3);LIE_HC_ROWS(4);LIE_HC_ROWS(5);
    LIE_HC_ROWS(6);LIE_HC_ROWS(7);LIE_HC_ROWS(8);
  }
#undef LIE_HC_ROWS
  return true;
}
extern "C" bool lie_hip_qwen_hc_pair_up_mix(const void *w,const float *lo,
    const float *xn,const float *iw,float *mixed,float *inject,float *gates,
    uint32_t rows,void *stream) {
  using namespace lie::qwen_hip::hc_pair;
  if(rows<2||rows>8||!aligned(w,8)||!aligned(lo,16)||!aligned(xn,4)||
     !aligned(mixed,4)||(iw&&(!aligned(iw,4)||!aligned(inject,4)))||
     (gates&&!aligned(gates,4)))return false;
#define LIE_HC_ROWS(N) case N: \
  up<N>(w,lo,xn,iw,mixed,inject,gates,static_cast<hipStream_t>(stream));break
  switch(rows) {
    LIE_HC_ROWS(2);LIE_HC_ROWS(3);LIE_HC_ROWS(4);LIE_HC_ROWS(5);
    LIE_HC_ROWS(6);LIE_HC_ROWS(7);LIE_HC_ROWS(8);
  }
#undef LIE_HC_ROWS
  return true;
}
