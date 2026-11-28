// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// One preserved numerical template for ordinary and fused projections.
#include "lie/hip_qwen_f16_projection.h"
#include "lie/hip_qwen_ssm_operand.h"
#include "f16_math.hpp"
#include "q8_layout.hpp"
#include "hc_mix_epilogue.hpp"
#include "hc_norm.hpp"
#include "rope.hpp"
#include "scalar.hpp"
#include "ssm_conv4.hpp"
#include <type_traits>
#if (defined(LIE_QWEN_SSM_LDS_COLOUR_ENABLED) && LIE_QWEN_SSM_LDS_COLOUR_ENABLED) || \
    (defined(LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC) && LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC)
#include "lie/qwen_ssm_component.h"
#include "lie/qwen_ssm_lds_layout.h"
#endif
#if (defined(LIE_QWEN_SSM_Q8_BUFFER_ENABLED) && LIE_QWEN_SSM_Q8_BUFFER_ENABLED) || \
    (defined(LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC) && LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC)
#include "ssm_q8_buffer.hpp"
#endif
#if (defined(LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC) && LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC) || \
    (defined(LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC) && LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC)
#include "lie/kernel_plan.h"
#include <cstdlib>
#endif
namespace lie::qwen_hip::f16_projection {
using namespace f16_math;
using namespace q8_layout;
using scalar::kThreads;
using scalar::SigmoidF;
using scalar::SiluF;
using scalar::SsmConv4Value;
using scalar::WaveSum;
using hc_mix::HcMixEpilogueVec4Kernel;
using hc_mix::HcMixEpilogueF16Kernel;
namespace {
constexpr unsigned kSsmProjectionTileTokens = 32;

// The fused projection leaves each 32-token tile's first and last three
// raw rows in qkv. Only the first three convolutions need another tile or
// the previous chunk's history; all other rows are produced in LDS.
__global__ void SsmConvBoundaryKernel(const float* qkv, const float* w,
                                      const float* history, float* out,
                                      std::uint32_t n_tokens,
                                      std::uint32_t channels,
                                      std::uint32_t stride) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t t = blockIdx.y * kSsmProjectionTileTokens + blockIdx.z;
  if (c >= channels || t >= n_tokens) {
    return;
  }
  const float4 taps = *reinterpret_cast<const float4*>(w + c * 4);
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int src = static_cast<int>(t) - 3 + j;
    v[j] = src < 0 ? history[static_cast<std::size_t>(src + 3) * channels + c]
                   : qkv[static_cast<std::size_t>(src) * stride + c];
  }
  out[static_cast<std::size_t>(t) * channels + c] =
      SsmConv4Value(taps, v[0], v[1], v[2], v[3]);
}

// Optional output layout for the stacked QKV projection. The projection's
// 256-row tile covers one query, gate, key or value head.
struct AttentionProjectionOutput {
  const float* q_gamma;
  const float* k_gamma;
  float* query;
  float* gate;
  __half* keys;
  __half* values;
  const std::uint32_t* position;
  float theta;
  float eps;
  const lie_qwen_device_rope* rope;
};

/// Dense F16 WMMA GEMM over Q8_0 or F16 weights: block = BM rows x BN tokens,
/// BK 32-element K blocks per LDS stage, waves = WM row groups x WN token
/// groups. The codes are dequantized to F16 once per stage as they are
/// committed to LDS (magic-number F16 construction, exact for a Q8_0 code),
/// and the activations are F16 rows [batch][k], so the matrix cores
/// accumulate in F32 with no per-block scaling. F16 weights skip decoding
/// and use the same ordered K16 products. y is [batch][m].
template<int BM, int BN, int BK, int WM, int WN, int kRowGroup = 1,
         bool kHcMix = false, bool kSsmConv = false, bool kAttention = false,
         bool kHalfWeights = false, bool kHcUpChains = false,
         bool kSsmScratchReuse = false, bool kPreparedSsmWeights = false,
         bool kSsmSlidingEpilogue = false>
__launch_bounds__(kHcUpChains ? 512 : 256) __global__ void DenseF16GEMMKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ y, std::size_t batch, std::size_t runtime_m,
    std::size_t runtime_k,
    const std::conditional_t<kHalfWeights, float, __half>* xn = nullptr,
    __half* mixed_half = nullptr, void* mixed_q8 = nullptr,
    const float* conv_w = nullptr, float* conv_out = nullptr,
    AttentionProjectionOutput attention = {}) {
#define LIE_QWEN_SSM_PLANAR 0
#include "f16_projection_body.inc"
#undef LIE_QWEN_SSM_PLANAR
}

#if (defined(LIE_QWEN_SSM_Q8_BUFFER_ENABLED) && LIE_QWEN_SSM_Q8_BUFFER_ENABLED) || \
    (defined(LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC) && LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC)
#include "ssm_q8_address_kernel.inc"
#endif

#if (defined(LIE_QWEN_SSM_LDS_COLOUR_ENABLED) && LIE_QWEN_SSM_LDS_COLOUR_ENABLED) || \
    (defined(LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC) && LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC)
#include "ssm_lds_layout_kernel.inc"
#endif

__device__ __forceinline__ float4 NormViewNormalize4(float4 value,const float* g,float scale) {
  const float4 gamma=Load4(g);
  // Match the selected producer's actual F32 multiply tree; no contraction
  // into the following FMA/half conversion and no precision conversion.
  float4 factor{__fmul_rn(scale,gamma.x),__fmul_rn(scale,gamma.y),
    __fmul_rn(scale,gamma.z),__fmul_rn(scale,gamma.w)};
  // HIP's multiply intrinsic alone does not prevent an enclosing fast-math
  // consumer from reassociating this tree. Keep both original F32 roundings
  // before the mixer FMA, just as the materialized producer anchors its row.
  asm("" : "+v"(factor.x), "+v"(factor.y), "+v"(factor.z), "+v"(factor.w));
  float4 n{__fmul_rn(value.x,factor.x),__fmul_rn(value.y,factor.y),
    __fmul_rn(value.z,factor.z),__fmul_rn(value.w,factor.w)};
  asm("" : "+v"(n.x), "+v"(n.y), "+v"(n.z), "+v"(n.w));
  return n;
}
__device__ __forceinline__ float4 NormViewLoad4(const float* r,const float* g,float scale) {
  return NormViewNormalize4(Load4(r),g,scale);
}
template<int BM=256,int BN=128,int BK=1,int WM=4,int WN=2,int kRowGroup=8,
    bool kHcMix=true,bool kSsmConv=false,bool kAttention=false,
    bool kHalfWeights=true,bool kHcUpChains=true,bool kSsmScratchReuse=false,
    bool kPreparedSsmWeights=false,bool kSsmSlidingEpilogue=false>
__launch_bounds__(512) __global__ void HcQ8NormViewMix(
    const void* __restrict__ w,const __half* __restrict__ x,float* __restrict__ y,
    std::size_t batch,const float* xn,__half* mixed_half,void* mixed_q8,
    const float* norm_gamma,const float* norm_scales) {
  constexpr std::size_t runtime_m=10240,runtime_k=320;
  const float* conv_w=nullptr; float* conv_out=nullptr;
  AttentionProjectionOutput attention{};
#define LIE_QWEN_SSM_PLANAR 0
#define LIE_HC_Q8_NORM_VIEW 1
#include "f16_projection_body.inc"
#undef LIE_HC_Q8_NORM_VIEW
#undef LIE_QWEN_SSM_PLANAR
}

#if defined(LIE_QWEN_HC_VIEW_PARALLEL_DIAGNOSTIC) && LIE_QWEN_HC_VIEW_PARALLEL_DIAGNOSTIC
#include "hc_q8_view_parallel.hpp"
#endif

#if defined(LIE_QWEN_HC_MIX_PARALLEL_DIAGNOSTIC) && LIE_QWEN_HC_MIX_PARALLEL_DIAGNOSTIC
#include "hc_mix_parallel.hpp"
#endif

#if defined(LIE_QWEN_SSM_PLANAR_DIAGNOSTIC) && LIE_QWEN_SSM_PLANAR_DIAGNOSTIC
// Same BM/BN/BK, cooperative ownership, dequantization and WMMA as the native
// SSM. Only immutable Q8 load addresses use the lossless planar mirror.
template<int BM=256,int BN=128,int BK=2,int WM=8,int WN=1,int kRowGroup=1,
         bool kHcMix=false,bool kSsmConv=true,bool kAttention=false,
         bool kHalfWeights=false,bool kHcUpChains=false,
         bool kSsmScratchReuse=false,bool kPreparedSsmWeights=false,
         bool kSsmSlidingEpilogue=false>
__launch_bounds__(256) __global__ void DenseF16SsmPlanarKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ y, std::size_t batch, std::size_t runtime_m,
    std::size_t runtime_k, const __half* xn, __half* mixed_half, void* mixed_q8,
    const float* conv_w, float* conv_out,
    AttentionProjectionOutput attention = {}) {
  static_assert(BM==256&&BN==128&&BK==2&&WM==8&&WN==1&&kRowGroup==1&&
    kSsmConv&&!kHcMix&&!kAttention&&!kHalfWeights&&!kHcUpChains&&
    !kSsmScratchReuse&&!kPreparedSsmWeights&&!kSsmSlidingEpilogue);
#define LIE_QWEN_SSM_PLANAR 1
#include "f16_projection_body.inc"
#undef LIE_QWEN_SSM_PLANAR
}

#endif

#if defined(LIE_QWEN_SSM_PANEL8_DIAGNOSTIC) && LIE_QWEN_SSM_PANEL8_DIAGNOSTIC
// Same BM/BN/BK, cooperative ownership, dequantization and WMMA as the native
// SSM. Only immutable Q8 load addresses use the lossless local eight-block panels.
template<int BM=256,int BN=128,int BK=2,int WM=8,int WN=1,int kRowGroup=1,
         bool kHcMix=false,bool kSsmConv=true,bool kAttention=false,
         bool kHalfWeights=false,bool kHcUpChains=false,
         bool kSsmScratchReuse=false,bool kPreparedSsmWeights=false,
         bool kSsmSlidingEpilogue=false>
__launch_bounds__(256) __global__ void DenseF16SsmPanelKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ y, std::size_t batch, std::size_t runtime_m,
    std::size_t runtime_k, const __half* xn, __half* mixed_half, void* mixed_q8,
    const float* conv_w, float* conv_out,
    AttentionProjectionOutput attention = {}) {
  static_assert(BM==256&&BN==128&&BK==2&&WM==8&&WN==1&&kRowGroup==1&&
    kSsmConv&&!kHcMix&&!kAttention&&!kHalfWeights&&!kHcUpChains&&
    !kSsmScratchReuse&&!kPreparedSsmWeights&&!kSsmSlidingEpilogue);
#define LIE_QWEN_SSM_PLANAR 2
#include "f16_projection_body.inc"
#undef LIE_QWEN_SSM_PLANAR
}

#endif

#if defined(LIE_QWEN_SSM_WAVE16_DIAGNOSTIC) && LIE_QWEN_SSM_WAVE16_DIAGNOSTIC
// Same output tile and K16 products, twice the cooperating waves. Two cohorts
// reuse the native eight transpose slices; no larger LDS allocation is needed.
template<int BM=256,int BN=128,int BK=2,int WM=8,int WN=2,int kRowGroup=1,
         bool kHcMix=false,bool kSsmConv=true,bool kAttention=false,
         bool kHalfWeights=false,bool kHcUpChains=false,
         bool kSsmScratchReuse=false,bool kPreparedSsmWeights=false,
         bool kSsmSlidingEpilogue=false>
__launch_bounds__(512) __global__ void DenseF16SsmWave16Kernel(
    const void* __restrict__ w,const __half* __restrict__ x,float* __restrict__ y,
    std::size_t batch,std::size_t runtime_m,std::size_t runtime_k,
    const __half* xn,__half* mixed_half,void* mixed_q8,
    const float* conv_w,float* conv_out,AttentionProjectionOutput attention={}) {
#define LIE_QWEN_SSM_PLANAR 0
#define LIE_QWEN_SSM_WAVE16 1
#include "f16_projection_body.inc"
#undef LIE_QWEN_SSM_WAVE16
#undef LIE_QWEN_SSM_PLANAR
}
#endif

#if defined(LIE_QWEN_SSM_FULL_TOKENS_DIAGNOSTIC) && LIE_QWEN_SSM_FULL_TOKENS_DIAGNOSTIC
// Keep the full native160-byte argument frame. Only the already-admitted
// complete token tiles remove tail predicates; all numerical work is shared.
template<int BM=256,int BN=128,int BK=2,int WM=8,int WN=1,int kRowGroup=1,
         bool kHcMix=false,bool kSsmConv=true,bool kAttention=false,
         bool kHalfWeights=false,bool kHcUpChains=false,
         bool kSsmScratchReuse=false,bool kPreparedSsmWeights=false,
         bool kSsmSlidingEpilogue=false>
__launch_bounds__(256) __global__ void DenseF16SsmFullTokensKernel(
    const void* __restrict__ w,const __half* __restrict__ x,float* __restrict__ y,
    std::size_t runtime_batch,std::size_t runtime_m,std::size_t runtime_k,
    const __half* xn,__half* mixed_half,void* mixed_q8,
    const float* conv_w,float* conv_out,AttentionProjectionOutput attention={}) {
  (void)runtime_batch;
  constexpr std::size_t batch=2048;
#define LIE_QWEN_SSM_PLANAR 0
#define LIE_QWEN_SSM_FULL_TOKENS 1
#include "f16_projection_body.inc"
#undef LIE_QWEN_SSM_FULL_TOKENS
#undef LIE_QWEN_SSM_PLANAR
}
#endif

#if defined(LIE_QWEN_SSM_INPUT_LATE_DIAGNOSTIC) && LIE_QWEN_SSM_INPUT_LATE_DIAGNOSTIC
// Same tile, original Q8/F16 math and convolution. Only the current B panel
// is loaded at commit; there is no B register lookahead across matrix work.
template<int BM=256,int BN=128,int BK=2,int WM=8,int WN=1,int kRowGroup=1,
         bool kHcMix=false,bool kSsmConv=true,bool kAttention=false,
         bool kHalfWeights=false,bool kHcUpChains=false,
         bool kSsmScratchReuse=false,bool kPreparedSsmWeights=false,
         bool kSsmSlidingEpilogue=false>
__launch_bounds__(256) __global__ void DenseF16SsmInputLateKernel(
    const void* __restrict__ w,const __half* __restrict__ x,float* __restrict__ y,
    std::size_t batch,std::size_t runtime_m,std::size_t runtime_k,
    const __half* xn,__half* mixed_half,void* mixed_q8,
    const float* conv_w,float* conv_out,AttentionProjectionOutput attention={}) {
#define LIE_QWEN_SSM_PLANAR 0
#define LIE_QWEN_SSM_INPUT_LATE 1
#include "f16_projection_body.inc"
#undef LIE_QWEN_SSM_INPUT_LATE
#undef LIE_QWEN_SSM_PLANAR
}
#endif

#if defined(LIE_QWEN_SSM_FEATURE_REUSE_DIAGNOSTIC) && LIE_QWEN_SSM_FEATURE_REUSE_DIAGNOSTIC
// Twice the useful features per original input tile. One K32 stage fits
// the unchanged operands plus two retired output cohorts in40KiB LDS.
template<int BM=512,int BN=128,int BK=1,int WM=16,int WN=1,int kRowGroup=1,
         bool kHcMix=false,bool kSsmConv=true,bool kAttention=false,
         bool kHalfWeights=false,bool kHcUpChains=false,
         bool kSsmScratchReuse=false,bool kPreparedSsmWeights=false,
         bool kSsmSlidingEpilogue=false>
__launch_bounds__(512) __global__ void DenseF16SsmFeatureReuseKernel(
    const void* __restrict__ w,const __half* __restrict__ x,float* __restrict__ y,
    std::size_t batch,std::size_t runtime_m,std::size_t runtime_k,
    const __half* xn,__half* mixed_half,void* mixed_q8,
    const float* conv_w,float* conv_out,AttentionProjectionOutput attention={}) {
#define LIE_QWEN_SSM_PLANAR 0
#define LIE_QWEN_SSM_FEATURE_REUSE 1
#include "f16_projection_body.inc"
#undef LIE_QWEN_SSM_FEATURE_REUSE
#undef LIE_QWEN_SSM_PLANAR
}
#endif

bool AttentionF16GemmOwned(const void* weights, const __half* input,
                      const float* q_gamma, const float* k_gamma, float* query,
                      float* gate, __half* keys, __half* values,
                      std::uint32_t n_tokens, const std::uint32_t* position,
                      float theta, float eps, hipStream_t stream,
                      const lie_qwen_device_rope* rope, const lie_qwen_f16_projection_plan& plan) {
  const AttentionProjectionOutput output{q_gamma, k_gamma,  query, gate, keys,
                                         values,  position, theta, eps,  rope};
  hipLaunchKernelGGL(
      (DenseF16GEMMKernel<256, 128, 2, 8, 1, 1, false, false, true>),
      dim3(plan.grid_x, plan.grid_y), dim3(plan.threads), 0, stream, weights,
      input, nullptr, n_tokens, 13312, 2560, nullptr, nullptr, nullptr, nullptr,
      nullptr, output);
  return true;
}

bool HcMixF16GemmOwned(const void* up, const __half* low_rank, const __half* xn,
                  const float* inject_w, float* mixed, __half* mixed_half,
                  void* mixed_q8, float* inject, std::uint32_t n_tokens,
                  std::uint32_t hidden, std::uint32_t rank,
                  hipStream_t stream, const lie_qwen_f16_projection_plan& plan) {

  const dim3 grid(plan.grid_x, plan.grid_y);
  hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 1, 4, 2, 8, true>), grid,
                     dim3(plan.threads), 0, stream, up, low_rank, mixed, n_tokens,
                     4 * hidden, rank, xn, mixed_half, mixed_q8);
  if (inject_w != nullptr) {
    const dim3 inject_grid(plan.inject_parts, n_tokens);
    hipLaunchKernelGGL((HcMixEpilogueF16Kernel<false>), inject_grid,
                       dim3(plan.inject_threads), 0, stream, xn, nullptr, inject_w,
                       nullptr, nullptr, nullptr, inject, hidden);
  }
  return true;
}

bool HcMixRawF16GemmOwned(const void* up, const __half* low_rank, const float* xn,
                     const float* inject_w, float* mixed, __half* mixed_half,
                     float* inject, std::uint32_t n_tokens,
                     std::uint32_t hidden, std::uint32_t rank,
                     hipStream_t stream, const lie_qwen_f16_projection_plan& plan) {

  // Original half weights and the existing F32 normalized streams. Interleave
  // gate rows only in the fetch addresses; no persistent weight repacking.
  const dim3 grid(plan.grid_x, plan.grid_y);
  hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 1, 4, 2, 8, true, false,
                                         false, true, true>),
                     grid, dim3(plan.threads), 0, stream, up, low_rank, mixed, n_tokens,
                     4 * hidden, rank, xn, mixed_half, nullptr);
  if (inject_w != nullptr) {
    // Keep the original F32 inject products, partials and reduction order.
    // This specialization omits only the gate read and mixed-row output.
    hipLaunchKernelGGL((HcMixEpilogueVec4Kernel<float, false>),
                       dim3(n_tokens, plan.inject_parts),
                       dim3(plan.inject_threads), 0, stream, xn, nullptr, inject_w,
                       nullptr, inject, hidden);
  }
  return true;
}

bool HcMixRawQ8F16GemmOwned(const void* up, const __half* low_rank, const float* xn,
                       const float* inject_w, float* mixed, __half* mixed_half,
                       void* mixed_q8, float* inject, std::uint32_t n_tokens,
                       std::uint32_t hidden, std::uint32_t rank,
                       hipStream_t stream, const lie_qwen_f16_projection_plan& plan) {

  // Original half weights and the existing F32 normalized streams. Interleave
  // gate rows only in the fetch addresses; no persistent weight repacking.
  const dim3 grid(plan.grid_x, plan.grid_y);
  hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 1, 4, 2, 8, true, false,
                                         false, true, true>),
                     grid, dim3(plan.threads), 0, stream, up, low_rank, mixed, n_tokens,
                     4 * hidden, rank, xn, mixed_half, mixed_q8);
  if (hipGetLastError() != hipSuccess)
    return false;
  if (inject_w != nullptr) {
    // Keep the original F32 inject products, partials and reduction order.
    // This specialization omits only the gate read and mixed-row output.
    hipLaunchKernelGGL((HcMixEpilogueVec4Kernel<float, false>),
                       dim3(n_tokens, plan.inject_parts),
                       dim3(plan.inject_threads), 0, stream, xn, nullptr, inject_w,
                       nullptr, inject, hidden);
  }
  return hipGetLastError() == hipSuccess;
}

bool UnquantizedF16GemmOwned(const void* w, const __half* x, float* out,
                        std::size_t batch, std::size_t m, std::size_t k,
                        hipStream_t stream, const lie_qwen_f16_projection_plan& plan) {
  // Original F16 HC weights use the same raw-half WMMA pipeline as the
  // unquantized router. Retain the two FP32 K16 accumulation chains; only
  // macro-tile geometry differs. The caller has already narrowed inputs.
  if (plan.route == LIE_QWEN_F16_HALF_HC_DOWN) {
    // Group all five row tiles around one 128-token input stripe. The
    // original F16 full-batch input alone exceeds the 32 MiB cache.
    hipLaunchKernelGGL(
        (DenseF16GEMMKernel<64, 128, 2, 2, 4, 5, false, false, false, true>),
        dim3(plan.grid_x, plan.grid_y), dim3(plan.threads), 0, stream, w, x, out,
        batch, m, k);
    return true;
  }
  if (plan.route == LIE_QWEN_F16_HALF_HC_UP) {
    hipLaunchKernelGGL(
        (DenseF16GEMMKernel<128, 128, 1, 4, 2, 8, false, false, false, true>),
        dim3(plan.grid_x, plan.grid_y), dim3(plan.threads), 0, stream, w, x, out,
        batch, m, k);
    return true;
  }
  hipLaunchKernelGGL(
      (DenseF16GEMMKernel<64, 64, 2, 2, 4, 1, false, false, false, true>),
      dim3(plan.grid_x, plan.grid_y), dim3(plan.threads), 0, stream, w, x,
      out, batch, m, k);
  return true;
}

bool DenseF16GemmOwned(const void* w, const __half* x, float* out, std::size_t batch,
                  std::size_t m, std::size_t k, hipStream_t stream, const lie_qwen_f16_projection_plan& plan) {

  // The same tile plan as the W8A8 route: a 128-token macro tile for wide
  // batches, 64-row tiles for narrow projections, 64 tokens below 96.
  constexpr int kBM = 128;
  if (plan.route == LIE_QWEN_F16_OUTPUT_TILE128) {
    // Plain K6144 output: no SSM/convolution transpose or history. Preserve
    // each output's K16 sequence; trade output reuse for fewer live fragments.
    hipLaunchKernelGGL((DenseF16GEMMKernel<128, 128, 2, 4, 2>),
                      dim3(plan.grid_x, plan.grid_y),dim3(plan.threads),0,stream,
                      w,x,out,batch,m,k);
  } else if (plan.route == LIE_QWEN_F16_NARROW) {
    constexpr int kBN = 128;
    constexpr int kNarrowBM = 64;
    const dim3 grid(plan.grid_x, plan.grid_y);
    hipLaunchKernelGGL((DenseF16GEMMKernel<kNarrowBM, kBN, 2, 2, 4>), grid,
                       dim3(plan.threads), 0, stream, w, x, out, batch, m, k);
  } else if (plan.route != LIE_QWEN_F16_SHORT) {
    // 64 x 64 wave tiles: half the LDS fragment bytes per matrix product
    // of the 32 x 64 tile (the F16 fragments are twice the int8 ones).
    constexpr int kWideBM = 256;
    constexpr int kBN = 128;
    const dim3 grid(plan.grid_x, plan.grid_y);
    if (plan.route == LIE_QWEN_F16_HC_UP) {
      hipLaunchKernelGGL((DenseF16GEMMKernel<kWideBM, kBN, 1, 4, 2, 8>), grid,
                         dim3(plan.threads), 0, stream, w, x, out, batch, m, k);
    } else if (plan.route == LIE_QWEN_F16_EIGHT_ROWS) {
      // Eight row groups reuse each weight fragment across all token tiles
      // and keep fewer weight fragments live. K accumulation is unchanged.
      hipLaunchKernelGGL((DenseF16GEMMKernel<kWideBM, kBN, 2, 8, 1>), grid,
                         dim3(plan.threads), 0, stream, w, x, out, batch, m, k);
    } else {
      hipLaunchKernelGGL((DenseF16GEMMKernel<kWideBM, kBN, 1, 4, 2>), grid,
                         dim3(plan.threads), 0, stream, w, x, out, batch, m, k);
    }
  } else {
    constexpr int kBN = 64;
    const dim3 grid(plan.grid_x, plan.grid_y);
    hipLaunchKernelGGL((DenseF16GEMMKernel<kBM, kBN, 4, 4, 2>), grid,
                       dim3(plan.threads), 0, stream, w, x, out, batch, m, k);
  }
  return true;
}

template<bool kPreparedWeights = false, bool kPlanarWeights = false,
         bool kWave16 = false>
bool DenseF16SsmGemmOwned(const void* w, const __half* x, const float* conv_w,
                     const float* history, float* qkvz, float* convolved,
                     std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
                     std::uint32_t channels, std::uint32_t kernel,
                     hipStream_t stream, const lie_qwen_f16_projection_plan& plan) {

#if !defined(LIE_QWEN_SSM_WAVE16_DIAGNOSTIC) || !LIE_QWEN_SSM_WAVE16_DIAGNOSTIC
  static_assert(!kWave16,"SSM sixteen-wave ownership is diagnostic only");
#endif
#if !defined(LIE_QWEN_SSM_PLANAR_DIAGNOSTIC) || !LIE_QWEN_SSM_PLANAR_DIAGNOSTIC
  static_assert(!kPlanarWeights, "Planar SSM is a rejected diagnostic only");
#endif
  // Keep one complete compile-time selection chain. A preprocessor-disabled
  // alternative must not leave an `else` attached to a static_assert and then
  // enqueue the native route a second time with the diagnostic block size.
  if constexpr(kWave16) {
#if defined(LIE_QWEN_SSM_WAVE16_DIAGNOSTIC) && LIE_QWEN_SSM_WAVE16_DIAGNOSTIC
    static_assert(!kPreparedWeights && !kPlanarWeights);
    hipLaunchKernelGGL((DenseF16SsmWave16Kernel<>),
                     dim3(plan.grid_x,plan.grid_y),dim3(plan.threads),0,stream,
                     w,x,qkvz,n_tokens,m,k,nullptr,nullptr,nullptr,conv_w,convolved);
#endif
  } else if constexpr(kPlanarWeights) {
#if defined(LIE_QWEN_SSM_PLANAR_DIAGNOSTIC) && LIE_QWEN_SSM_PLANAR_DIAGNOSTIC
    static_assert(!kPreparedWeights);
    hipLaunchKernelGGL((DenseF16SsmPlanarKernel<>),
                     dim3(plan.grid_x,plan.grid_y),dim3(plan.threads),0,stream,
                     w,x,qkvz,n_tokens,m,k,nullptr,nullptr,nullptr,conv_w,convolved);
#endif
  } else if constexpr(kPreparedWeights) {
    hipLaunchKernelGGL((DenseF16GEMMKernel<256,128,2,8,1,1,false,true,
                                        false,false,false,false,true>),
                     dim3(plan.grid_x,plan.grid_y),dim3(plan.threads),0,stream,
                     w,x,qkvz,n_tokens,m,k,nullptr,nullptr,nullptr,conv_w,convolved);
  } else if(plan.route == LIE_QWEN_F16_CONV_SLIDING) {
    hipLaunchKernelGGL((DenseF16GEMMKernel<256,128,2,8,1,1,false,true,
                                        false,false,false,false,false,true>),
                     dim3(plan.grid_x,plan.grid_y),dim3(plan.threads),0,stream,
                     w,x,qkvz,n_tokens,m,k,nullptr,nullptr,nullptr,conv_w,convolved);
  } else if(plan.route == LIE_QWEN_F16_CONV_TILE128) {
    hipLaunchKernelGGL((DenseF16GEMMKernel<128, 128, 2, 4, 2, 1, false, true>),
                     dim3(plan.grid_x, plan.grid_y), dim3(plan.threads), 0,
                     stream, w, x, qkvz, n_tokens, m, k, nullptr, nullptr,
                     nullptr, conv_w, convolved);
  } else if(plan.route == LIE_QWEN_F16_CONV_ASPECT) {
    // Same tile area, K stages and 2x8 accumulator fragments per wave as
    // the original. Trade duplicate Q8 decoding for F16 token delivery.
    hipLaunchKernelGGL((DenseF16GEMMKernel<128, 256, 2, 4, 2, 1, false, true>),
                     dim3(plan.grid_x, plan.grid_y), dim3(plan.threads), 0,
                     stream, w, x, qkvz, n_tokens, m, k, nullptr, nullptr,
                     nullptr, conv_w, convolved);
  } else if(plan.route == LIE_QWEN_F16_CONV_TILE64) {
    hipLaunchKernelGGL((DenseF16GEMMKernel<256, 64, 1, 8, 1, 1, false, true>),
                     dim3(plan.grid_x, plan.grid_y), dim3(plan.threads), 0,
                     stream, w, x, qkvz, n_tokens, m, k, nullptr, nullptr,
                     nullptr, conv_w, convolved);
  } else if(plan.route == LIE_QWEN_F16_CONV_TILE64_COMPACT) {
    hipLaunchKernelGGL((DenseF16GEMMKernel<256, 64, 1, 8, 1, 1, false, true,
                                        false, false, false, true>),
                     dim3(plan.grid_x, plan.grid_y), dim3(plan.threads), 0,
                     stream, w, x, qkvz, n_tokens, m, k, nullptr, nullptr,
                     nullptr, conv_w, convolved);
  } else {
    hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 2, 8, 1, 1, false, true>),
                     dim3(plan.grid_x, plan.grid_y), dim3(plan.threads), 0,
                     stream, w, x, qkvz, n_tokens, m, k, nullptr, nullptr,
                     nullptr, conv_w, convolved);
  }
  hipLaunchKernelGGL(
      SsmConvBoundaryKernel,
      dim3(plan.boundary_grid_x, plan.boundary_grid_y, 3),
      dim3(kWave16 ? 256 : plan.threads), 0, stream, qkvz, conv_w, history, convolved, n_tokens,
      channels, m);
  return true;
}
}
}

extern "C" bool lie_hip_qwen_dense_f16(const void* w,const void* input,float* out,
    size_t n,size_t m,size_t k,void* stream) {
  lie_qwen_f16_projection_plan p{};
  if(!w||!input||!out||!lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_DENSE_Q8,n,m,k,&p))return false;
  return lie::qwen_hip::f16_projection::DenseF16GemmOwned(w,static_cast<const __half*>(input),out,n,m,k,static_cast<hipStream_t>(stream),p);
}
extern "C" bool lie_hip_qwen_dense_f16_output_variant(bool tile128,const void* w,
    const void* input,float* out,size_t n,size_t m,size_t k,void* stream) {
  lie_qwen_f16_projection_plan p{};
  if(!w||!input||!out||reinterpret_cast<uintptr_t>(w)%2||
     reinterpret_cast<uintptr_t>(input)%16||reinterpret_cast<uintptr_t>(out)%4||
     !lie_qwen_f16_output_variant_plan_make(tile128,n,m,k,&p))return false;
  return lie::qwen_hip::f16_projection::DenseF16GemmOwned(w,
      static_cast<const __half*>(input),out,n,m,k,static_cast<hipStream_t>(stream),p);
}
extern "C" bool lie_hip_qwen_unquantized_f16(const void* w,const void* input,float* out,
    size_t n,size_t m,size_t k,void* stream) {
  lie_qwen_f16_projection_plan p{};
  if(!w||!input||!out||!lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_DENSE_HALF,n,m,k,&p))return false;
  return lie::qwen_hip::f16_projection::UnquantizedF16GemmOwned(w,static_cast<const __half*>(input),out,n,m,k,static_cast<hipStream_t>(stream),p);
}
extern "C" bool lie_hip_qwen_f16_attention(const void* w,const void* input,
    const lie_qwen_attention_projection_output* output,uint32_t n,void* stream) {
  lie_qwen_f16_projection_plan p{};
  if(!w||!input||!output||!output->q_gamma||!output->k_gamma||!output->query||!output->gate||!output->keys||!output->values||!output->position||!lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_ATTENTION,n,13312,2560,&p))return false;
  const auto& o=*output;
  return lie::qwen_hip::f16_projection::AttentionF16GemmOwned(w,static_cast<const __half*>(input),o.q_gamma,o.k_gamma,o.query,o.gate,static_cast<__half*>(o.keys),static_cast<__half*>(o.values),n,o.position,o.theta,o.eps,static_cast<hipStream_t>(stream),o.rope,p);
}
extern "C" bool lie_hip_qwen_f16_hc_mix(lie_qwen_f16_projection_kind kind,
    const void* up,const void* low_rank,const void* xn,const float* inject_w,
    float* mixed,void* mixed_half,void* mixed_q8,float* inject,uint32_t n,
    uint32_t hidden,uint32_t rank,void* stream) {
  lie_qwen_f16_projection_plan p{};
  if(!up||!low_rank||!xn||!mixed||(inject_w&&!inject)||
    (kind==LIE_QWEN_F16_HC_MIX_RAW_Q8&&!mixed_q8)||hidden!=2560||rank!=320||!lie_qwen_f16_projection_plan_make(kind,n,10240,rank,&p))return false;
  using namespace lie::qwen_hip::f16_projection;
  const auto st=static_cast<hipStream_t>(stream);
  if(p.route==LIE_QWEN_F16_MIX_Q8)
    return HcMixF16GemmOwned(up,static_cast<const __half*>(low_rank),static_cast<const __half*>(xn),inject_w,mixed,static_cast<__half*>(mixed_half),mixed_q8,inject,n,hidden,rank,st,p);
  if(p.route==LIE_QWEN_F16_MIX_RAW)
    return HcMixRawF16GemmOwned(up,static_cast<const __half*>(low_rank),static_cast<const float*>(xn),inject_w,mixed,static_cast<__half*>(mixed_half),inject,n,hidden,rank,st,p);
  if(p.route==LIE_QWEN_F16_MIX_RAW_Q8)
    return HcMixRawQ8F16GemmOwned(up,static_cast<const __half*>(low_rank),static_cast<const float*>(xn),inject_w,mixed,static_cast<__half*>(mixed_half),mixed_q8,inject,n,hidden,rank,st,p);
  return false;
}
extern "C" bool lie_hip_qwen_hc_q8_norm_view_mix(
    const lie_qwen_hqv_binding* b,void* stream) {
  lie_qwen_f16_projection_plan p{};
  if (!lie_qwen_hqv_valid(b) || !lie_qwen_f16_projection_plan_make(
      LIE_QWEN_F16_HC_MIX_RAW_Q8,b->rows,10240,320,&p)) return false;
  const auto f=[&](unsigned i){return static_cast<float*>(b->span[i].data);};
  hipLaunchKernelGGL((lie::qwen_hip::f16_projection::HcQ8NormViewMix<>),
      dim3(p.grid_x,p.grid_y),dim3(p.threads),0,static_cast<hipStream_t>(stream),
      b->span[LIE_QWEN_HQV_UP_W].data,
      static_cast<const __half*>(b->span[LIE_QWEN_HQV_LOW_HALF].data),
      f(LIE_QWEN_HQV_MIX),b->rows,f(LIE_QWEN_HQV_RES),
      static_cast<__half*>(b->span[LIE_QWEN_HQV_MIX_HALF].data),
      b->span[LIE_QWEN_HQV_Q8].data,f(LIE_QWEN_HQV_GAMMA),f(LIE_QWEN_HQV_SCALES));
  return hipGetLastError()==hipSuccess;
}

#if defined(LIE_QWEN_HC_VIEW_PARALLEL_DIAGNOSTIC) && LIE_QWEN_HC_VIEW_PARALLEL_DIAGNOSTIC
#include "hc_q8_view_parallel_entry.inc"
#endif

extern "C" bool lie_hip_qwen_f16_ssm(const void* w,const void* input,const float* conv_w,
    const float* history,float* qkv,float* convolved,uint32_t n,uint32_t m,uint32_t k,
    uint32_t channels,uint32_t taps,void* stream) {
  return lie_hip_qwen_f16_ssm_variant(false,w,input,conv_w,history,qkv,convolved,
                                    n,m,k,channels,taps,stream);
}
#if defined(LIE_QWEN_SSM_GRID4_FIXED_ENABLED) && LIE_QWEN_SSM_GRID4_FIXED_ENABLED
#include "lie/qwen_ssm_grid.h"
#include "ssm-grid4-fixed-kernel.inc"
#endif
#include "ssm_q8_model_entry.inc"

extern "C" bool lie_hip_qwen_f16_ssm_schedule(lie_qwen_ssm_schedule schedule,
    const void* w,const void* input,const float* conv_w,const float* history,
    float* qkv,float* convolved,uint32_t n,uint32_t m,uint32_t k,
    uint32_t channels,uint32_t taps,void* stream) {
  lie_qwen_f16_projection_plan p{};
  if(!w||!input||!conv_w||!history||!qkv||!convolved||channels!=10240||taps!=4||
    !lie_qwen_f16_ssm_schedule_plan_make(schedule,n,m,k,&p))return false;
  return lie::qwen_hip::f16_projection::DenseF16SsmGemmOwned(w,
      static_cast<const __half*>(input),conv_w,history,qkv,convolved,n,m,k,
      channels,taps,static_cast<hipStream_t>(stream),p);
}

#if defined(LIE_QWEN_SSM_GROUP4_DIAGNOSTIC) && LIE_QWEN_SSM_GROUP4_DIAGNOSTIC
extern "C" bool lie_hip_qwen_f16_ssm_group4(const void* w,const void* input,
    const float* conv_w,const float* history,float* qkv,float* convolved,
    uint32_t n,uint32_t m,uint32_t k,uint32_t channels,uint32_t taps,void* stream) {
  lie_qwen_f16_projection_plan p{};
  if(!w||!input||!conv_w||!history||!qkv||!convolved||channels!=10240||taps!=4||
     reinterpret_cast<uintptr_t>(w)%2||reinterpret_cast<uintptr_t>(input)%16||
     reinterpret_cast<uintptr_t>(qkv)%16||reinterpret_cast<uintptr_t>(convolved)%16||
     reinterpret_cast<uintptr_t>(conv_w)%16||reinterpret_cast<uintptr_t>(history)%16||
     !lie_qwen_f16_ssm_group4_plan_make(n,m,k,&p))return false;
  using namespace lie::qwen_hip::f16_projection;
  hipLaunchKernelGGL((DenseF16GEMMKernel<256,128,2,8,1,4,false,true>),
      dim3(p.grid_x,p.grid_y),dim3(p.threads),0,static_cast<hipStream_t>(stream),
      w,static_cast<const __half*>(input),qkv,n,m,k,nullptr,nullptr,nullptr,
      conv_w,convolved);
  hipLaunchKernelGGL(SsmConvBoundaryKernel,
      dim3(p.boundary_grid_x,p.boundary_grid_y,3),dim3(256),0,
      static_cast<hipStream_t>(stream),qkv,conv_w,history,convolved,n,channels,m);
  return true;
}
#endif

#if defined(LIE_QWEN_SSM_WAVE16_DIAGNOSTIC) && LIE_QWEN_SSM_WAVE16_DIAGNOSTIC
extern "C" bool lie_hip_qwen_f16_ssm_wave16(const void* w,const void* input,
    const float* conv_w,const float* history,float* qkv,float* convolved,
    uint32_t n,uint32_t m,uint32_t k,uint32_t channels,uint32_t taps,void* stream) {
  lie_qwen_f16_projection_plan p{};
  if(!w||!input||!conv_w||!history||!qkv||!convolved||channels!=10240||taps!=4||
     reinterpret_cast<uintptr_t>(w)%2||reinterpret_cast<uintptr_t>(input)%16||
     reinterpret_cast<uintptr_t>(qkv)%16||reinterpret_cast<uintptr_t>(convolved)%16||
     reinterpret_cast<uintptr_t>(conv_w)%16||reinterpret_cast<uintptr_t>(history)%16||
     !lie_qwen_f16_ssm_wave16_plan_make(n,m,k,&p))return false;
  return lie::qwen_hip::f16_projection::DenseF16SsmGemmOwned<false,false,true>(
      w,static_cast<const __half*>(input),conv_w,history,qkv,convolved,n,m,k,
      channels,taps,static_cast<hipStream_t>(stream),p);
}
#endif

#if defined(LIE_QWEN_SSM_FULL_TOKENS_DIAGNOSTIC) && LIE_QWEN_SSM_FULL_TOKENS_DIAGNOSTIC
#include "ssm_full_tokens_entry.inc"
#endif

#if defined(LIE_QWEN_SSM_INPUT_LATE_DIAGNOSTIC) && LIE_QWEN_SSM_INPUT_LATE_DIAGNOSTIC
extern "C" bool lie_hip_qwen_f16_ssm_input_late(const void* w,const void* input,
    const float* conv_w,const float* history,float* qkv,float* convolved,
    uint32_t n,uint32_t m,uint32_t k,uint32_t channels,uint32_t taps,void* stream) {
  lie_qwen_f16_projection_plan p{};
  if(!w||!input||!conv_w||!history||!qkv||!convolved||channels!=10240||taps!=4||
     reinterpret_cast<uintptr_t>(w)%2||reinterpret_cast<uintptr_t>(input)%16||
     reinterpret_cast<uintptr_t>(qkv)%16||reinterpret_cast<uintptr_t>(convolved)%16||
     reinterpret_cast<uintptr_t>(conv_w)%16||reinterpret_cast<uintptr_t>(history)%16||
     !lie_qwen_f16_ssm_input_late_plan_make(n,m,k,&p))return false;
  using namespace lie::qwen_hip::f16_projection;
  hipLaunchKernelGGL((DenseF16SsmInputLateKernel<>),
      dim3(p.grid_x,p.grid_y),dim3(p.threads),0,static_cast<hipStream_t>(stream),
      w,static_cast<const __half*>(input),qkv,n,m,k,nullptr,nullptr,nullptr,
      conv_w,convolved);
  if(hipGetLastError()!=hipSuccess)return false;
  hipLaunchKernelGGL(SsmConvBoundaryKernel,
      dim3(p.boundary_grid_x,p.boundary_grid_y,3),dim3(256),0,
      static_cast<hipStream_t>(stream),qkv,conv_w,history,convolved,n,channels,m);
  return hipGetLastError()==hipSuccess;
}
#endif

#if defined(LIE_QWEN_SSM_FEATURE_REUSE_DIAGNOSTIC) && LIE_QWEN_SSM_FEATURE_REUSE_DIAGNOSTIC
extern "C" bool lie_hip_qwen_f16_ssm_feature_reuse(const void* w,const void* input,
    const float* conv_w,const float* history,float* qkv,float* convolved,
    uint32_t n,uint32_t m,uint32_t k,uint32_t channels,uint32_t taps,void* stream) {
  lie_qwen_f16_projection_plan p{};
  if(!w||!input||!conv_w||!history||!qkv||!convolved||channels!=10240||taps!=4||
     reinterpret_cast<uintptr_t>(w)%2||reinterpret_cast<uintptr_t>(input)%16||
     reinterpret_cast<uintptr_t>(qkv)%16||reinterpret_cast<uintptr_t>(convolved)%16||
     reinterpret_cast<uintptr_t>(conv_w)%16||reinterpret_cast<uintptr_t>(history)%16||
     !lie_qwen_f16_ssm_feature_reuse_plan_make(n,m,k,&p))return false;
  using namespace lie::qwen_hip::f16_projection;
  hipLaunchKernelGGL((DenseF16SsmFeatureReuseKernel<>),
      dim3(p.grid_x,p.grid_y),dim3(p.threads),0,static_cast<hipStream_t>(stream),
      w,static_cast<const __half*>(input),qkv,n,m,k,nullptr,nullptr,nullptr,
      conv_w,convolved);
  if(hipGetLastError()!=hipSuccess)return false;
  hipLaunchKernelGGL(SsmConvBoundaryKernel,
      dim3(p.boundary_grid_x,p.boundary_grid_y,3),dim3(256),0,
      static_cast<hipStream_t>(stream),qkv,conv_w,history,convolved,n,channels,m);
  return hipGetLastError()==hipSuccess;
}
#endif

extern "C" int lie_hip_qwen_ssm_operand_apply(const lie_qwen_ssm_operand_io *io,
    const lie_qwen_ssm_operand_plan *p,void *stream) {
  lie_qwen_f16_projection_plan launch{};
  if(!lie_qwen_ssm_operand_io_valid(io,p)||
     !lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_SSM,io->rows,p->m,p->k,&launch))return -1;
  lie::qwen_hip::f16_projection::DenseF16SsmGemmOwned<true>(io->operand,
    static_cast<const __half *>(io->input),io->conv_weights,io->history,
    io->qkv,io->convolved,io->rows,p->m,p->k,10240,4,
    static_cast<hipStream_t>(stream),launch);
  return hipGetLastError()==hipSuccess?0:-3;
}

#if defined(LIE_QWEN_SSM_PLANAR_DIAGNOSTIC) && LIE_QWEN_SSM_PLANAR_DIAGNOSTIC
extern "C" int lie_hip_qwen_ssm_planar_apply(const lie_qwen_ssm_operand_io *io,
    const lie_qwen_q8_planar_plan *p,void *stream) {
  lie_qwen_f16_projection_plan launch{};
  if(!lie_qwen_ssm_planar_io_valid(io,p)||
     !lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_SSM,io->rows,p->m,p->k,&launch))return -1;
  lie::qwen_hip::f16_projection::DenseF16SsmGemmOwned<false,true>(io->operand,
    static_cast<const __half *>(io->input),io->conv_weights,io->history,
    io->qkv,io->convolved,io->rows,p->m,p->k,10240,4,
    static_cast<hipStream_t>(stream),launch);
  return hipGetLastError()==hipSuccess?0:-3;
}
#endif

#if defined(LIE_QWEN_SSM_PANEL8_DIAGNOSTIC) && LIE_QWEN_SSM_PANEL8_DIAGNOSTIC
extern "C" int lie_hip_qwen_ssm_panel_apply(const lie_qwen_ssm_operand_io *io,
    const lie_qwen_ssm_panel_plan *p,void *stream) {
  lie_qwen_f16_projection_plan launch{};
  if(!lie_qwen_ssm_panel_io_valid(io,p)||
     !lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_SSM,io->rows,p->m,p->k,&launch))return -1;
  using namespace lie::qwen_hip::f16_projection;
  hipLaunchKernelGGL((DenseF16SsmPanelKernel<>),
    dim3(launch.grid_x,launch.grid_y),dim3(launch.threads),0,
    static_cast<hipStream_t>(stream),io->operand,
    static_cast<const __half*>(io->input),io->qkv,io->rows,p->m,p->k,
    nullptr,nullptr,nullptr,io->conv_weights,io->convolved);
  if(hipGetLastError()!=hipSuccess)return -3;
  hipLaunchKernelGGL(SsmConvBoundaryKernel,
    dim3(launch.boundary_grid_x,launch.boundary_grid_y,3),dim3(256),0,
    static_cast<hipStream_t>(stream),io->qkv,io->conv_weights,io->history,
    io->convolved,io->rows,10240,p->m);
  return hipGetLastError()==hipSuccess?0:-3;
}
#endif

#if defined(LIE_QWEN_SSM_GRID4_FIXED_ENABLED) && LIE_QWEN_SSM_GRID4_FIXED_ENABLED
#include "lie/qwen_ssm_grid.h"
#include "ssm_packed.hpp"

extern "C" bool lie_hip_qwen_ssm_project_panel16(const void* weights,
    const void* panel, float* out, void* stream) {
  lie_qwen_f16_projection_plan plan{};
  if (!weights || !panel || !out ||
      ((reinterpret_cast<std::uintptr_t>(panel) | reinterpret_cast<std::uintptr_t>(out)) & 15u) != 0 ||
      !lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_DENSE_Q8, 2048, 2560, 6144, &plan))
    return false;
  using namespace lie::qwen_hip::f16_projection;
  hipLaunchKernelGGL((DenseF16GdnPanel16InputKernel<256, 128, 2, 8, 1>), dim3(plan.grid_x, plan.grid_y),
      dim3(plan.threads), 0, static_cast<hipStream_t>(stream), weights,
      static_cast<const __half*>(panel), out, 2048, 2560, 6144);
  return hipGetLastError() == hipSuccess;
}

extern "C" bool lie_hip_qwen_hc_pack_ssm_input(const void* up, const void* low,
    const lie_qwen_hc_norm_state* norm, void* packed, void* stream) {
  lie_qwen_f16_projection_plan p{};
  if (!norm || norm->rows != 2048 || !norm->residual || !norm->gamma || !norm->scales ||
      !up || !low || !packed ||
      !lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_HC_MIX_RAW, 2048, 10240, 320, &p))
    return false;
  using namespace lie::qwen_hip::f16_projection;
  hipLaunchKernelGGL((HcNormViewWithSsmPanel<>), dim3(p.grid_x, p.grid_y), dim3(p.threads), 0,
      static_cast<hipStream_t>(stream), up, static_cast<const __half*>(low),
      nullptr, 2048, norm->residual, nullptr, packed, norm->gamma, norm->scales);
  return hipGetLastError() == hipSuccess;
}

static bool PackedSsmProjection(const lie_qwen_ssm_packed_binding* b,
                                bool publish_boundary, void* stream) {
  lie_qwen_f16_projection_plan ssm{}, alpha{};
  if (!lie_qwen_ssm_packed_plan(b, &ssm, &alpha))
    return false;
  using namespace lie::qwen_hip::f16_projection;
  const auto queue = static_cast<hipStream_t>(stream);
  const auto* input = static_cast<const __half*>(b->packed_input);
  hipLaunchKernelGGL((DenseF16SsmGrid4VectorWindowKernel<>), dim3(ssm.grid_x, ssm.grid_y),
      dim3(ssm.threads), 0, queue, b->weights, input, b->qkv, 2048, 16384, 2560,
      nullptr, nullptr, nullptr, b->coefficients, b->convolved, AttentionProjectionOutput{});
  if (hipGetLastError() != hipSuccess)
    return false;
  if (publish_boundary) {
    hipLaunchKernelGGL(SsmConvBoundaryKernel, dim3(ssm.boundary_grid_x, ssm.boundary_grid_y, 3),
        dim3(256), 0, queue, b->qkv, b->coefficients, b->history, b->convolved, 2048, 10240, 16384);
    if (hipGetLastError() != hipSuccess)
      return false;
  }
  hipLaunchKernelGGL((DenseF16AlphaBetaPackedOnlyKernel<64,64,2,2,4,1,false,false,false,true>),
      dim3(alpha.grid_x, alpha.grid_y), dim3(alpha.threads), 0, queue, b->alpha_weights,
      input, b->alpha_beta, 2048, 96, 2560);
  return hipGetLastError() == hipSuccess;
}
extern "C" bool lie_hip_qwen_f16_ssm_packed(const lie_qwen_ssm_packed_binding* b, void* stream) {
  return PackedSsmProjection(b, true, stream);
}
extern "C" bool lie_hip_qwen_f16_ssm_packed_interior(const lie_qwen_ssm_packed_binding* b, void* stream) {
  return PackedSsmProjection(b, false, stream);
}
#endif

extern "C" bool lie_hip_qwen_hc_mix_parallel(const lie_qwen_hmp_binding* b,
    void* stream_handle) {
#if defined(LIE_QWEN_HC_MIX_PARALLEL_DIAGNOSTIC) && LIE_QWEN_HC_MIX_PARALLEL_DIAGNOSTIC
  if (!lie_qwen_hmp_valid(b)) return false;
  using namespace lie::qwen_hip::f16_projection;
  const auto f=[&](unsigned i) { return static_cast<float*>(b->span[i].data); };
  const auto s=static_cast<hipStream_t>(stream_handle);
  const auto* low=static_cast<const __half*>(b->span[LIE_QWEN_HMP_LOW].data);
  auto* half=static_cast<__half*>(b->span[LIE_QWEN_HMP_HALF].data);
  const auto* weights=b->span[LIE_QWEN_HMP_UP].data;
  void* q8=b->q8 ? b->span[LIE_QWEN_HMP_Q8].data : nullptr;
  const dim3 grid((b->rows+127)/128,40);
  if (b->deferred) {
    hipLaunchKernelGGL((HcMixParallelKernel<true>),grid,dim3(512),0,s,
        weights,low,f(LIE_QWEN_HMP_MIX),b->rows,10240,320,
        f(LIE_QWEN_HMP_NORM),half,q8,f(LIE_QWEN_HMP_SCALES),f(LIE_QWEN_HMP_GAMMA));
  } else {
    hipLaunchKernelGGL((HcMixParallelKernel<false>),grid,dim3(512),0,s,
        weights,low,f(LIE_QWEN_HMP_MIX),b->rows,10240,320,
        f(LIE_QWEN_HMP_NORM),half,q8,nullptr,nullptr);
  }
  return hipGetLastError()==hipSuccess;
#else
  (void)b; (void)stream_handle; return false;
#endif
}
