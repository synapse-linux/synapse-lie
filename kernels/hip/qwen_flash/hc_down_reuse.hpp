// SPDX-License-Identifier: MIT
// Same ggml/GSQHalo pin,license and exact two-chain arithmetic as hc_down_f16.
// Private reuse experiment plus fixed-BK matched control. No normal selector.
namespace lie::qwen_hip::hc_down {
namespace {
template<int BM,int BN,int WTM,int WTN,int BK>
__global__ void __launch_bounds__(256,1) HcDownReuseKernel(
    const std::uint16_t* __restrict__ W,const std::uint16_t* __restrict__ X,
    float* __restrict__ D,__half* __restrict__ H) {
  static_assert((BM==64&&BN==32&&WTM==16&&WTN==16&&BK==128)||
                (BM==160&&BN==64&&WTM==80&&WTN==16&&BK==128));
  constexpr int NBUF=1,M=320,K=10240,T=2048,ldw=10240,ldx=10240;
  constexpr float scale=0.25f;
#define LIE_HC_DOWN_SILU_HALF 1
#include "hc_down_f16_body.inc"
#undef LIE_HC_DOWN_SILU_HALF
}
}
}
