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
// Selected ggml-org/llama.cpp MIT helpers, via the pinned Gufo HIP adaptation.
// ggml pin5c0e9468378eba6bf3cc1989ff5d62fbbe4d9e3a; see port provenance.
#ifndef LIE_HIP_QWEN_MOE_BATCH_WAVE64_HPP
#define LIE_HIP_QWEN_MOE_BATCH_WAVE64_HPP
#include "moe_dot.hpp"
namespace lie::qwen_hip::moe_vector {
template<bool single_request, bool all_groups = false>
__launch_bounds__(64) static __global__ void mul_mat_vec_moe_batch(
    const void* __restrict__ gate, const void* __restrict__ up,
    const block_q8_1* __restrict__ input, const int32_t* __restrict__ storage,
    float* __restrict__ output, int k, int rows, int experts_used, int input_stride) {
  constexpr int tokens = MMVQ_MAX_BATCH_SIZE;
  const int count = storage[0];
  const int32_t* groups = storage + 1;
  // Every block consumes a bounded slice of the compact device list.
  // Keep arithmetic in the kernel body: extracting a shared device helper
  // changes FP32 contraction on the production compiler.
  for (int anchor = blockIdx.y; anchor < count; anchor += gridDim.y) {
    constexpr int qk = QK_K;
    constexpr int qi = QI4_K;
    constexpr int vdr = VDR_Q4_K_Q8_1_MMVQ;
    constexpr int blocks_per_iter = vdr * 32 / qi;
    constexpr auto dot = vec_dot_q4_K_q8_1;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const bool is_up = tid >= 32;
    const int row0 = blockIdx.x * 2;
    const auto& group = reinterpret_cast<const MoeBatchGroup*>(groups)[anchor];
    const int expert = group.expert;
    const auto token_row = [&](int t) { return group.token[t]; };
    const auto token_slots = [&](int t) { return group.slots[t]; };
    if (expert < 0) {
      if (!single_request && expert == -2 && tid < 2 && row0 + tid < rows)
        output[group.anchor * rows + row0 + tid] = 0.0f;
      continue;
    }

    constexpr int columns = single_request ? 1 : tokens;
    int token = 0;
    if constexpr (!all_groups) {
      int active = 0;
#pragma unroll
      for (int t = 0; t < tokens; ++t) {
        if (token_slots(t) != 0) {
          ++active;
          token = t;
        }
      }
      if (single_request ? active != 1 : active <= 1)
        continue;
    }
    const void* weights = is_up ? up : gate;
    const int blocks_per_row = k / qk;
    uint32_t slots[columns];
#pragma unroll
    for (int t = 0; t < columns; ++t)
      slots[t] = token_slots(single_request ? token : t);
    float sum[columns][2] = {};
    for (int kb = lane / (qi / vdr); kb < blocks_per_row; kb += blocks_per_iter) {
      const int kqs = vdr * (lane % (qi / vdr));
      if constexpr (!single_request) {
        const Q4MoeFragment w0(
            weights, (expert * rows + row0) * blocks_per_row + kb, kqs);
        const Q4MoeFragment w1(
            weights, (expert * rows + min(row0 + 1, rows - 1)) * blocks_per_row + kb,
            kqs);
#pragma unroll
        for (int t = 0; t < columns; ++t) {
          if (slots[t] == 0)
            continue;
          const auto* x = input + token_row(t) * input_stride + kb * (qk / QK8_1);
          sum[t][0] += w0.Dot(x, kqs);
          sum[t][1] += w1.Dot(x, kqs);
        }
      } else {
#pragma unroll
        for (int t = 0; t < columns; ++t) {
          if (slots[t] == 0)
            continue;
#pragma unroll
          for (int r = 0; r < 2; ++r)
            sum[t][r] += dot(
                weights,
                input + token_row(single_request ? token : t) * input_stride +
                    kb * (qk / QK8_1),
                (expert * rows + min(row0 + r, rows - 1)) * blocks_per_row + kb,
                kqs);
        }
      }
    }

    // Gate and up stay in separate 32-lane halves to retain the scalar projection's
    // sum order, including the treatment of nonfinite quantization scales.
    __shared__ float values[columns][2][2];
#pragma unroll
    for (int t = 0; t < columns; ++t) {
      if (slots[t] == 0)
        continue;
#pragma unroll
      for (int r = 0; r < 2; ++r)
        sum[t][r] = warp_reduce_sum<32>(sum[t][r]);
      if (lane < 2)
        values[t][is_up][lane] = isfinite(sum[t][lane]) ? sum[t][lane] : 0.0f;
    }
    __syncthreads();
    if (!is_up && lane < 2 && row0 + lane < rows) {
#pragma unroll
      for (int t = 0; t < columns; ++t) {
        if (slots[t] == 0)
          continue;
        const float g = values[t][0][lane];
        const float u = values[t][1][lane];
        uint32_t bits = slots[t];
        while (bits) {
          const int slot = __ffs(static_cast<int>(bits)) - 1;
          output[(token_row(single_request ? token : t) * experts_used + slot) * rows +
                 row0 + lane] =
              (g * (1.0f / (1.0f + __expf(-g)))) * u;
          bits &= bits - 1;
        }
      }
    }
    __syncthreads();
  }
}


}
#endif
