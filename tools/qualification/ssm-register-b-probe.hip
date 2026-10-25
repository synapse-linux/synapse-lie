// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Numerical source derives from the recorded official MIT Gufo projection.
// Only B operand delivery changes. Native entries remain the control.
#include "../../kernels/hip/qwen_flash/f16_projection.hip"
#include "ssm-register-b-probe.h"
#include "ssm-register-b-map.h"
namespace lie::qwen_hip::f16_projection {
namespace {
template<int BM=256,int BN=128,int BK=2,int WM=8,int WN=1,int kRowGroup=1,
         bool kHcMix=false,bool kSsmConv=true,bool kAttention=false,
         bool kHalfWeights=false,bool kHcUpChains=false,bool kSsmScratchReuse=false,
         bool kPreparedSsmWeights=false,bool kSsmSlidingEpilogue=false>
__launch_bounds__(256) __global__ void DenseF16SsmRegisterBKernel(
    const void *__restrict__ w,const __half *__restrict__ x,float *__restrict__ y,
    size_t batch,size_t runtime_m,size_t runtime_k,const float *conv_w,
    float *conv_out) {
  __half *xn=nullptr,*mixed_half=nullptr;void *mixed_q8=nullptr;
  AttentionProjectionOutput attention{};
#define LIE_QWEN_SSM_PLANAR 0
#define LIE_QWEN_SSM_REGISTER_B 1
#include "../../kernels/hip/qwen_flash/f16_projection_body.inc"
#undef LIE_QWEN_SSM_REGISTER_B
#undef LIE_QWEN_SSM_PLANAR
}
}
}
extern "C" bool lie_qualify_ssm_register_b(const void *w,const void *input,
    const float *conv_w,const float *history,float *qkv,float *convolved,
    uint32_t n,uint32_t m,uint32_t k,uint32_t channels,uint32_t taps,void *stream) {
  lie_qwen_f16_projection_plan p{};
  if(!lie_qualify_ssm_binding_plan(w,input,conv_w,history,qkv,convolved,
      n,m,k,channels,taps,&p))return false;
  using namespace lie::qwen_hip::f16_projection;
  hipLaunchKernelGGL((DenseF16SsmRegisterBKernel<>),dim3(p.grid_x,p.grid_y),
      dim3(p.threads),0,static_cast<hipStream_t>(stream),w,
      static_cast<const __half *>(input),qkv,n,m,k,conv_w,convolved);
  if(hipGetLastError()!=hipSuccess)return false;
  hipLaunchKernelGGL(SsmConvBoundaryKernel,
      dim3(p.boundary_grid_x,p.boundary_grid_y,3),dim3(256),0,
      static_cast<hipStream_t>(stream),qkv,conv_w,history,convolved,n,channels,m);
  return hipGetLastError()==hipSuccess;
}
