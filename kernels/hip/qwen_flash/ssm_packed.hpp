// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
namespace lie::qwen_hip::f16_projection {
template<int BM=256,int BN=128,int BK=1,int WM=4,int WN=2,int kRowGroup=8,
    bool kHcMix=true,bool kSsmConv=false,bool kAttention=false,
    bool kHalfWeights=true,bool kHcUpChains=true,bool kSsmScratchReuse=false,
    bool kPreparedSsmWeights=false,bool kSsmSlidingEpilogue=false>
__launch_bounds__(512) __global__ void HcNormViewWithSsmPanel(
    const void* __restrict__ w,const __half* __restrict__ x,float* __restrict__ y,
    std::size_t batch,const float* xn,__half* mixed_half,void* mixed_q8,
    const float* norm_gamma,const float* norm_scales) {
  constexpr std::size_t runtime_m=10240,runtime_k=320;
  const float* conv_w=nullptr; float* conv_out=nullptr;
  AttentionProjectionOutput attention{};
#define LIE_QWEN_SSM_PLANAR 0
#define LIE_HC_Q8_NORM_VIEW 1
#define LIE_QWEN_PACKED_SSM_HC 1
#include "f16_projection_body.inc"
#undef LIE_QWEN_PACKED_SSM_HC
#undef LIE_HC_Q8_NORM_VIEW
#undef LIE_QWEN_SSM_PLANAR
}
}

namespace lie::qwen_hip::f16_projection {
namespace {
template<int BM=256,int BN=128,int BK=2,int WM=8,int WN=1,int kRowGroup=1,
    bool kHcMix=false,bool kSsmConv=true,bool kAttention=false,
    bool kHalfWeights=false,bool kHcUpChains=false,bool kSsmScratchReuse=false,
    bool kPreparedSsmWeights=false,bool kSsmSlidingEpilogue=false>
__launch_bounds__(256) __global__ void DenseF16SsmGrid4VectorWindowKernel(
    const void *__restrict__ w,const __half *__restrict__ x,float *__restrict__ y,
    std::size_t batch,std::size_t runtime_m,std::size_t runtime_k,
    const std::conditional_t<kHalfWeights,float,__half> *xn=nullptr,
    __half *mixed_half=nullptr,void *mixed_q8=nullptr,const float *conv_w=nullptr,
    float *conv_out=nullptr,AttentionProjectionOutput attention={}) {
  constexpr int AddressMode=2;
#define LIE_QWEN_SSM_PLANAR 0
#define LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER 1
#define LIE_QWEN_SSM_Q8_ADDRESS_QUALIFIER 1
#define LIE_QWEN_SSM_LDS_SLOT(k32,row,word) lie_ssm_lds_colour(k32,row,word)
#define LIE_QWEN_PACKED_SSM_GRID4 1
#include "ssm-grid4-fixed-body.inc"
#undef LIE_QWEN_PACKED_SSM_GRID4
#undef LIE_QWEN_SSM_LDS_SLOT
#undef LIE_QWEN_SSM_Q8_ADDRESS_QUALIFIER
#undef LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER
#undef LIE_QWEN_SSM_PLANAR
}
}
}

namespace lie::qwen_hip::f16_projection { namespace {
template<int BM, int BN, int BK, int WM, int WN, int kRowGroup = 1,
         bool kHcMix = false, bool kSsmConv = false, bool kAttention = false,
         bool kHalfWeights = false, bool kHcUpChains = false,
         bool kSsmScratchReuse = false, bool kPreparedSsmWeights = false,
         bool kSsmSlidingEpilogue = false>
__launch_bounds__(kHcUpChains ? 512 : 256) __global__ void DenseF16AlphaBetaPackedOnlyKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ y, std::size_t batch, std::size_t runtime_m,
    std::size_t runtime_k,
    const std::conditional_t<kHalfWeights, float, __half>* xn = nullptr,
    __half* mixed_half = nullptr, void* mixed_q8 = nullptr,
    const float* conv_w = nullptr, float* conv_out = nullptr,
    AttentionProjectionOutput attention = {}) {
#define LIE_QWEN_SSM_PLANAR 0
#define LIE_QWEN_PACKED_SSM_ALPHA 1
#include "f16_projection_body.inc"
#undef LIE_QWEN_PACKED_SSM_ALPHA
#undef LIE_QWEN_SSM_PLANAR
}

// Q8 SSM output over the adjacent GDN producer's F16 Panel16 loan.
template<int BM, int BN, int BK, int WM, int WN, int kRowGroup = 1,
         bool kHcMix = false, bool kSsmConv = false, bool kAttention = false,
         bool kHalfWeights = false, bool kHcUpChains = false,
         bool kSsmScratchReuse = false, bool kPreparedSsmWeights = false,
         bool kSsmSlidingEpilogue = false>
__launch_bounds__(256) __global__ void DenseF16GdnPanel16InputKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ y, std::size_t batch, std::size_t runtime_m,
    std::size_t runtime_k,
    const std::conditional_t<kHalfWeights, float, __half>* xn = nullptr,
    __half* mixed_half = nullptr, void* mixed_q8 = nullptr,
    const float* conv_w = nullptr, float* conv_out = nullptr,
    AttentionProjectionOutput attention = {}) {
  static_assert(BM == 256 && BN == 128 && BK == 2 && WM == 8 && WN == 1 &&
                !kSsmConv && !kHcMix && !kAttention && !kHalfWeights);
#define LIE_QWEN_SSM_PLANAR 0
#define LIE_QWEN_GDN_PANEL16_INPUT 1
#include "f16_projection_body.inc"
#undef LIE_QWEN_GDN_PANEL16_INPUT
#undef LIE_QWEN_SSM_PLANAR
}
} }
