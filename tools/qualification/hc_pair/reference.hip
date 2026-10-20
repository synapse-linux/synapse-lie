// SPDX-License-Identifier: MIT
// Immutable retained scalar fusion, compiled with the selected provider policy.
#include "../../../kernels/hip/qwen_flash/scalar.hpp"
#include <hip/hip_runtime.h>
namespace reference {
using lie::qwen_hip::scalar::WaveSum;
using lie::qwen_hip::scalar::SigmoidF;
#include "reference_up.inc"
}
extern "C" void reference_up(const void *w,const float *lo,const float *xn,
 const float *iw,float *mixed,float *inject,float *gates,unsigned rows,void *stream) {
 for(unsigned r=0;r<rows;++r)
  reference::HcScalarUpMix(static_cast<const __half*>(w),lo+r*320,xn+r*10240,
   iw,mixed+r*2560,iw?inject+r*40:nullptr,static_cast<hipStream_t>(stream),
   gates?gates+r*10240:nullptr);
}
