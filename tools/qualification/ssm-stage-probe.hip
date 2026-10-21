// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Include the actual provider, retaining its native control and boundary kernel.
// The shared numerical body is instantiated once more with diagnostic markers.
#include "../../kernels/hip/qwen_flash/f16_projection.hip"
#include "ssm-stage-probe.h"

namespace lie::qwen_hip::f16_projection {
namespace {
__device__ __forceinline__ void SsmStageMark(uint64_t *stamps,unsigned mark) {
  // Compiler anchors, not extra CTA barriers or device memory fences. The
  // samples delimit issued work; they do not drain outstanding memory stores.
  __builtin_amdgcn_sched_barrier(0);
  asm volatile("" ::: "memory");
  const auto tick=static_cast<uint64_t>(wall_clock64());
  if((threadIdx.x&31)==0) {
    const size_t wave=(static_cast<size_t>(blockIdx.y)*gridDim.x+blockIdx.x)*8+
                      threadIdx.x/32;
    reinterpret_cast<volatile uint64_t *>(stamps)[wave*3+mark]=tick;
  }
  asm volatile("" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
}

template<int BM=256,int BN=128,int BK=2,int WM=8,int WN=1,int kRowGroup=1,
         bool kHcMix=false,bool kSsmConv=true,bool kAttention=false,
         bool kHalfWeights=false,bool kHcUpChains=false,bool kSsmScratchReuse=false,
         bool kPreparedSsmWeights=false,bool kSsmSlidingEpilogue=false>
__launch_bounds__(256) __global__ void DenseF16SsmStageProbeKernel(
    const void *__restrict__ w,const __half *__restrict__ x,float *__restrict__ y,
    size_t batch,size_t runtime_m,size_t runtime_k,const float *conv_w,
    float *conv_out,uint64_t *__restrict__ stamps) {
  static_assert(BM==256&&BN==128&&BK==2&&WM==8&&WN==1&&kRowGroup==1&&
    kSsmConv&&!kHcMix&&!kAttention&&!kHalfWeights&&!kHcUpChains&&
    !kSsmScratchReuse&&!kPreparedSsmWeights&&!kSsmSlidingEpilogue);
  __half *xn=nullptr,*mixed_half=nullptr;void *mixed_q8=nullptr;
  AttentionProjectionOutput attention{};
#define LIE_QWEN_SSM_PLANAR 0
#define LIE_QWEN_SSM_STAGE_MARK(index) SsmStageMark(stamps,index)
#include "../../kernels/hip/qwen_flash/f16_projection_body.inc"
#undef LIE_QWEN_SSM_STAGE_MARK
#undef LIE_QWEN_SSM_PLANAR
}
}
}

extern "C" bool lie_qualify_ssm_stages(const void *w,const void *input,
    const float *conv_w,const float *history,float *qkv,float *convolved,
    uint32_t n,uint32_t m,uint32_t k,uint32_t channels,uint32_t taps,
    void *stream,uint64_t *stamps,size_t stamp_words) {
  lie_qwen_f16_projection_plan p{};
  if(!w||!input||!conv_w||!history||!qkv||!convolved||!stamps||
     channels!=10240||taps!=4||
     reinterpret_cast<uintptr_t>(w)%2||reinterpret_cast<uintptr_t>(input)%16||
     reinterpret_cast<uintptr_t>(qkv)%16||reinterpret_cast<uintptr_t>(convolved)%16||
     reinterpret_cast<uintptr_t>(conv_w)%16||reinterpret_cast<uintptr_t>(history)%16||
     reinterpret_cast<uintptr_t>(stamps)%alignof(uint64_t)||
     !lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_SSM,n,m,k,&p))return false;
  const size_t required=static_cast<size_t>(p.grid_x)*p.grid_y*8*3;
  if(stamp_words<required)return false;
  using namespace lie::qwen_hip::f16_projection;
  hipLaunchKernelGGL((DenseF16SsmStageProbeKernel<>),dim3(p.grid_x,p.grid_y),
      dim3(p.threads),0,static_cast<hipStream_t>(stream),w,
      static_cast<const __half *>(input),qkv,n,m,k,conv_w,convolved,stamps);
  if(hipGetLastError()!=hipSuccess)return false;
  hipLaunchKernelGGL(SsmConvBoundaryKernel,
      dim3(p.boundary_grid_x,p.boundary_grid_y,3),dim3(256),0,
      static_cast<hipStream_t>(stream),qkv,conv_w,history,convolved,n,channels,m);
  return hipGetLastError()==hipSuccess;
}
