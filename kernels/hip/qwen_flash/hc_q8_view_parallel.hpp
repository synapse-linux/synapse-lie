// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Private publication-only variant of the selected normalized-view mixer.
// The nine borrowed arguments and fixed M/K specialization match its parent.
template<int BM=256,int BN=128,int BK=1,int WM=4,int WN=2,int kRowGroup=8,
    bool kHcMix=true,bool kSsmConv=false,bool kAttention=false,
    bool kHalfWeights=true,bool kHcUpChains=true,bool kSsmScratchReuse=false,
    bool kPreparedSsmWeights=false,bool kSsmSlidingEpilogue=false>
__launch_bounds__(512) __global__ void HcQ8NormViewParallelKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ y, std::size_t batch, const float* xn,
    __half* mixed_half, void* mixed_q8, const float* norm_gamma,
    const float* norm_scales) {
  static_assert(BM==256&&BN==128&&BK==1&&WM==4&&WN==2&&kRowGroup==8&&
      kHcMix&&!kSsmConv&&!kAttention&&kHalfWeights&&kHcUpChains&&
      !kSsmScratchReuse&&!kPreparedSsmWeights&&!kSsmSlidingEpilogue);
  constexpr std::size_t runtime_m=10240, runtime_k=320;
  const float* conv_w=nullptr; float* conv_out=nullptr;
  AttentionProjectionOutput attention{};
#define LIE_QWEN_SSM_PLANAR 0
#define LIE_HC_Q8_NORM_VIEW 1
#define LIE_QWEN_HC_PARALLEL_EPILOGUE 1
#include "f16_projection_body.inc"
#undef LIE_QWEN_HC_PARALLEL_EPILOGUE
#undef LIE_HC_Q8_NORM_VIEW
#undef LIE_QWEN_SSM_PLANAR
}
