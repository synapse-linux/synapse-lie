// SPDX-License-Identifier: MIT
// Original Gufo F16 HC-down arithmetic; see third_party/gufo-NOTICE.
// Selected native body is included unchanged as the exact comparison control.
#include "../../kernels/hip/qwen_flash/small.hip"
#include "lie/qwen_hc_down_rowpair.h"

namespace lie::qwen_hip::hc_down_rowpair {
__global__ void HcDownRowPairF16Kernel(const __half *weights,
                                      const float *input, float *output) {
  constexpr unsigned K = 10240, Waves = 16;
  const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  const unsigned row = 2 * blockIdx.x;
  const __half *w0 = weights + std::size_t(row) * K;
  const __half *w1 = w0 + K;
  float acc0 = 0.0f, acc1 = 0.0f;
  for (unsigned i = threadIdx.x * 4; i < K; i += Waves * 32 * 4) {
    // Preserve the selected native F16 fast-math ISA's per-lane FMA order
    // 3,1,2,0. No half activation staging or changed reduction tree.
    const float x0 = input[i], x1 = input[i + 1];
    const float x2 = input[i + 2], x3 = input[i + 3];
    acc0 = __fmaf_rn(__half2float(w0[i + 3]), x3, acc0);
    acc0 = __fmaf_rn(__half2float(w0[i + 1]), x1, acc0);
    acc0 = __fmaf_rn(__half2float(w0[i + 2]), x2, acc0);
    acc0 = __fmaf_rn(__half2float(w0[i]), x0, acc0);
    acc1 = __fmaf_rn(__half2float(w1[i + 3]), x3, acc1);
    acc1 = __fmaf_rn(__half2float(w1[i + 1]), x1, acc1);
    acc1 = __fmaf_rn(__half2float(w1[i + 2]), x2, acc1);
    acc1 = __fmaf_rn(__half2float(w1[i]), x0, acc1);
  }
  __shared__ float partial[2][Waves];
  const float reduced0 = scalar::WaveSum(acc0), reduced1 = scalar::WaveSum(acc1);
  if (lane == 0) {
    partial[0][wave] = reduced0;
    partial[1][wave] = reduced1;
  }
  __syncthreads();
  if (wave == 0) {
    const float total0 = scalar::WaveSum(lane < Waves ? partial[0][lane] : 0.0f);
    const float total1 = scalar::WaveSum(lane < Waves ? partial[1][lane] : 0.0f);
    if (lane == 0) {
      output[row] = total0;
      output[row + 1] = total1;
    }
  }
}
}
#include "../../kernels/hip/qwen_flash/hc_down_rowpair_entry.inc"
