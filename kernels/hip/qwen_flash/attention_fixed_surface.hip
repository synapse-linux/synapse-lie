// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Owned caller specialization from the R459/R479 qualified numerical body.
// One normal/diagnostic TU includes native exports exactly once.
#if !((defined(LIE_QWEN_ATTENTION_FIXED_SURFACE_ENABLED) && LIE_QWEN_ATTENTION_FIXED_SURFACE_ENABLED) || \
      (defined(LIE_QWEN_ATTENTION_FIXED_SURFACE_MODEL_DIAGNOSTIC) && LIE_QWEN_ATTENTION_FIXED_SURFACE_MODEL_DIAGNOSTIC))
#error "Enable the qualified attention caller or its isolated comparison"
#endif
#include "f16_projection.hip"

namespace lie::qwen_hip::f16_projection {
namespace {
template<int BM, int BN, int BK, int WM, int WN, int kRowGroup=1,
         bool kHcMix=false, bool kSsmConv=false, bool kAttention=false,
         bool kHalfWeights=false, bool kHcUpChains=false,
         bool kSsmScratchReuse=false, bool kPreparedSsmWeights=false,
         bool kSsmSlidingEpilogue=false>
__launch_bounds__(256) __global__ void AttentionFixedShapeKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ y, std::size_t batch, std::size_t runtime_m,
    std::size_t runtime_k, const __half* xn, __half* mixed_half,
    void* mixed_q8, const float* conv_w, float* conv_out,
    AttentionProjectionOutput attention) {
  static_assert(BM==256&&BN==128&&BK==2&&WM==8&&WN==1&&kRowGroup==1&&
      kAttention&&!kHcMix&&!kSsmConv&&!kHalfWeights&&!kHcUpChains&&
      !kSsmScratchReuse&&!kPreparedSsmWeights&&!kSsmSlidingEpilogue);
  // Only these two source aliases change. Keep the native argument surface,
  // dynamic token/tail handling, Q8 reconstruction, K16 order and epilogue.
#define runtime_m (std::size_t{13312})
#define runtime_k (std::size_t{2560})
#define LIE_QWEN_SSM_PLANAR 0
#include "f16_projection_body.inc"
#undef LIE_QWEN_SSM_PLANAR
#undef runtime_k
#undef runtime_m
}

template<int BM, int BN, int BK, int WM, int WN, int kRowGroup=1,
         bool kHcMix=false, bool kSsmConv=false, bool kAttention=false,
         bool kHalfWeights=false, bool kHcUpChains=false,
         bool kSsmScratchReuse=false, bool kPreparedSsmWeights=false,
         bool kSsmSlidingEpilogue=false>
__launch_bounds__(256) __global__ void Q4FinalQkvTiles(
    const void* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ y, std::size_t batch, std::size_t runtime_m,
    std::size_t runtime_k, const __half* xn, __half* mixed_half,
    void* mixed_q8, const float* conv_w, float* conv_out,
    AttentionProjectionOutput attention) {
  static_assert(BM==256&&BN==128&&BK==2&&WM==8&&WN==1&&kRowGroup==1&&
      kAttention&&!kHcMix&&!kSsmConv&&!kHalfWeights&&!kHcUpChains&&
      !kSsmScratchReuse&&!kPreparedSsmWeights&&!kSsmSlidingEpilogue);
  // Only these two source aliases change. Keep the native argument surface,
  // dynamic token/tail handling, Q8 reconstruction, K16 order and epilogue.
#define runtime_m (std::size_t{13312})
#define runtime_k (std::size_t{2560})
#define LIE_QWEN_SSM_PLANAR 0
#define LIE_QWEN_Q4_FINAL_QKV_TILES 1
  const unsigned final_tile_id = blockIdx.x;
#include "f16_projection_body.inc"
#undef LIE_QWEN_Q4_FINAL_QKV_TILES
#undef LIE_QWEN_SSM_PLANAR
#undef runtime_k
#undef runtime_m
}
}
}

static bool LaunchAttentionFixedSurface(const void* w, const void* input,
    const lie_qwen_attention_projection_output* output,
    std::uint32_t n, bool compact, void* stream) {
  lie_qwen_f16_projection_plan p{};
  if(!w||!input||!output||!output->q_gamma||!output->k_gamma||
     !output->query||!output->gate||!output->keys||!output->values||
     !output->position||!lie_qwen_f16_projection_plan_make(
       LIE_QWEN_F16_ATTENTION,n,13312,2560,&p))return false;
  using namespace lie::qwen_hip::f16_projection;
  const auto& o=*output;
  const AttentionProjectionOutput a{o.q_gamma,o.k_gamma,o.query,o.gate,
      static_cast<__half*>(o.keys),static_cast<__half*>(o.values),
      o.position,o.theta,o.eps,o.rope};
  if (compact) {
    hipLaunchKernelGGL((Q4FinalQkvTiles<256,128,2,8,1,1,false,false,true>),
        dim3(112,1,1), dim3(p.threads), 0, static_cast<hipStream_t>(stream), w,
        static_cast<const __half*>(input), nullptr, n, 13312, 2560, nullptr,
        nullptr, nullptr, nullptr, nullptr, a);
    return hipGetLastError() == hipSuccess;
  }
  hipLaunchKernelGGL((AttentionFixedShapeKernel<256,128,2,8,1,1,false,false,true>),dim3(p.grid_x,p.grid_y),
      dim3(p.threads),0,static_cast<hipStream_t>(stream),w,
      static_cast<const __half*>(input),nullptr,n,13312,2560,nullptr,
      nullptr,nullptr,nullptr,nullptr,a);
  return true;
}

extern "C" bool lie_hip_qwen_f16_attention_fixed_surface(const void* w,
    const void* input, const lie_qwen_attention_projection_output* output,
    std::uint32_t n, void* stream) {
  return LaunchAttentionFixedSurface(w, input, output, n, false, stream);
}

extern "C" bool lie_hip_qwen_q4_final_qkv_tiles(const void* w, const void* input,
    const lie_qwen_attention_projection_output* output, void* stream) {
  return LaunchAttentionFixedSurface(w, input, output, 2048, true, stream);
}
