// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Included in the owned F16 numerical namespace; no model/state ownership.
template<bool kDeferredNorm>
__launch_bounds__(512) __global__ void HcMixParallelKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ y, std::size_t batch, std::size_t runtime_m,
    std::size_t runtime_k, const float* xn, __half* mixed_half, void* mixed_q8,
    const float* norm_scales, const float* norm_gamma) {
  constexpr int BM=256, BN=128, BK=1, WM=4, WN=2, kRowGroup=8;
  constexpr bool kHcMix=true, kSsmConv=false, kAttention=false,
      kHalfWeights=true, kHcUpChains=true, kSsmScratchReuse=false,
      kPreparedSsmWeights=false, kSsmSlidingEpilogue=false;
  const float* conv_w=nullptr; float* conv_out=nullptr;
  AttentionProjectionOutput attention{};
#define LIE_QWEN_SSM_PLANAR 0
#define LIE_QWEN_HC_PARALLEL_EPILOGUE 1
#include "f16_projection_body.inc"
#undef LIE_QWEN_HC_PARALLEL_EPILOGUE
#undef LIE_QWEN_SSM_PLANAR
}
