// SPDX-License-Identifier: MIT
#include "lie/hip_qwen_matrix.h"
#include "f16_math.hpp"
#include "scalar.hpp"
#include "lie/qwen_hc.h"
namespace lie::qwen_hip::hc_down {
using namespace f16_math;
// SPDX-License-Identifier: MIT
/*
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
// Adapted from Aristo94/GSQHalo.cpp,
// pin5fc881b114c1ea130f5df6a30a98be2f8d397de6, ggml/src/ggml-cuda/mmb.cu
// mmb_hcd_kernel and fragment loaders. LIE adaptation: original F16 operands,
// two K16 chains, gfx1151 only. Arithmetic equivalence to hipBLASLt7526 is not
// asserted.
namespace {
typedef std::uint32_t HcDownVector4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ v16h HcDownFragment16(const std::uint16_t* p) {
  const HcDownVector4 v0 = *(const HcDownVector4*)p,
                      v1 = *(const HcDownVector4*)(p + 8);
  return __builtin_bit_cast(
      v16h, __builtin_shufflevector(v0, v1, 0, 1, 2, 3, 4, 5, 6, 7));
}
// Original F16 HC weights and activations; native16-byte loads, BK256
// staging, one LDS buffer and direct F32 stores. No model conversion.
template<int BM, int BN, int WTM, int WTN, int BK, int NBUF = 2>
__global__ void __launch_bounds__(256, 1)
    HcDownBk256Kernel(const std::uint16_t* __restrict__ W,
                      const std::uint16_t* __restrict__ X,
                      float* __restrict__ D, const int M, const int K,
                      const int T, const int ldw, const int ldx) {
#define LIE_HC_DOWN_SILU_HALF 0
#include "hc_down_f16_body.inc"
#undef LIE_HC_DOWN_SILU_HALF
}

#if (defined(LIE_QWEN_HC_DOWN_CHAIN_ENABLED) && LIE_QWEN_HC_DOWN_CHAIN_ENABLED) || \
    (defined(LIE_QWEN_HC_DOWN_CHAIN_DIAGNOSTIC) && LIE_QWEN_HC_DOWN_CHAIN_DIAGNOSTIC)
template<int BM=64,int BN=32,int WTM=16,int WTN=16,int BK=256,int NBUF=1>
__global__ void __launch_bounds__(256,1) HcDownSiluHalfKernel(
    const std::uint16_t* __restrict__ W,const std::uint16_t* __restrict__ X,
    float* __restrict__ D,const int M,const int K,const int T,
    const int ldw,const int ldx,__half* __restrict__ H,float scale) {
#define LIE_HC_DOWN_SILU_HALF 1
#include "hc_down_f16_body.inc"
#undef LIE_HC_DOWN_SILU_HALF
}
#endif

}  // namespace

}
#if !defined(LIE_QWEN_HC_DOWN_TEMPLATE_ONLY)
extern "C" bool lie_hip_qwen_hc_down_bk256_f16(const void* w, const void* input, float* out,
                        std::size_t batch, std::size_t m, std::size_t k,
                        void* queue) {
  const auto* x=static_cast<const __half*>(input);
  const auto stream=static_cast<hipStream_t>(queue);
  using namespace lie::qwen_hip::hc_down;
  if (!w || !x || !out || batch < 96 || batch > 8192 || m != 320 || k != 10240)
    return false;
  hipLaunchKernelGGL((HcDownBk256Kernel<64, 32, 16, 16, 256, 1>),
                     dim3(5, (batch + 31) / 32), dim3(256), 0, stream,
                     static_cast<const std::uint16_t*>(w),
                     reinterpret_cast<const std::uint16_t*>(x), out, 320, 10240,
                     static_cast<int>(batch), 10240, 10240);
  return hipGetLastError() == hipSuccess;
}

#if defined(LIE_QWEN_HC_HALF_STAGE_DIAGNOSTIC) && LIE_QWEN_HC_HALF_STAGE_DIAGNOSTIC
// Same64x32 output tile and two ordered K16 accumulation chains. Half the
// stage length makes two LDS buffers fit the original~50KiB envelope.
extern "C" bool lie_hip_qwen_hc_down_half_stage_f16(const void* w,
    const void* input,float* out,std::size_t batch,std::size_t m,std::size_t k,
    void* queue) {
  using namespace lie::qwen_hip::hc_down;
  if(!w||!input||!out||batch<96||batch>8192||m!=320||k!=10240||
     reinterpret_cast<std::uintptr_t>(w)%16||
     reinterpret_cast<std::uintptr_t>(input)%16||
     reinterpret_cast<std::uintptr_t>(out)%4)return false;
  hipLaunchKernelGGL((HcDownBk256Kernel<64,32,16,16,128,2>),
      dim3(5,(batch+31)/32),dim3(256),0,static_cast<hipStream_t>(queue),
      static_cast<const std::uint16_t*>(w),
      static_cast<const std::uint16_t*>(input),out,320,10240,
      static_cast<int>(batch),10240,10240);
  return hipGetLastError()==hipSuccess;
}
#endif
#if (defined(LIE_QWEN_HC_DOWN_CHAIN_ENABLED) && LIE_QWEN_HC_DOWN_CHAIN_ENABLED) || \
    (defined(LIE_QWEN_HC_DOWN_CHAIN_DIAGNOSTIC) && LIE_QWEN_HC_DOWN_CHAIN_DIAGNOSTIC)
extern "C" bool lie_hip_qwen_hc_down_silu_half(
    const lie_qwen_hc_down_chain_bindings* b,void* stream) {
  lie_qwen_hc_down_chain_plan p{};
  if(!lie_qwen_hc_down_chain_plan_make(b,&p))return false;
  hipLaunchKernelGGL((lie::qwen_hip::hc_down::HcDownSiluHalfKernel<>),
    dim3(p.grid_x,p.grid_y),dim3(p.threads),0,static_cast<hipStream_t>(stream),
    static_cast<const std::uint16_t*>(b->weights),
    static_cast<const std::uint16_t*>(b->input),b->activated,320,10240,
    static_cast<int>(b->rows),10240,10240,static_cast<__half*>(b->half),p.scale);
  return hipGetLastError()==hipSuccess;
}
#endif
#if defined(LIE_QWEN_HC_DOWN_HALF_ONLY_DIAGNOSTIC) && LIE_QWEN_HC_DOWN_HALF_ONLY_DIAGNOSTIC
#include "hc_down_half_only.hpp"
#endif
#endif  // !LIE_QWEN_HC_DOWN_TEMPLATE_ONLY
