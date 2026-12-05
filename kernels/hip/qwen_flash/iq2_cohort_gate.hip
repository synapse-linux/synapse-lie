// SPDX-License-Identifier: MIT
#include "lie/hip_qwen_moe_vector.h"
#include "lie/hip_qwen_vector.h"
#include "moe_vector.hpp"

#if LIE_QWEN_IQ2_COHORT_GFX1151
namespace lie::qwen_hip::moe_vector {
template<bool reuse_weights>
__launch_bounds__(64) static __global__ void Iq2CrossSliceGate(
    const block_iq2_xxs* gate, const block_iq2_xxs* up, const block_q8_1* input,
    const int32_t* storage, float* output) {
  constexpr int k = 2560, rows = 640, experts_used = 10;
  constexpr int blocks_per_row = k / QK_K;
  constexpr int vdr = VDR_IQ2_XXS_Q8_1_MMVQ, qi = QI2_XXS;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  constexpr int columns = MMVQ_MAX_BATCH_SIZE;
  const auto group_id = blockIdx.y;
  if (group_id >= static_cast<uint32_t>(storage[0]))
    return;
  const auto& group = reinterpret_cast<const MoeBatchGroup*>(storage + 1)[group_id];
  const int expert = group.expert;
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const bool is_up = tid >= 32;
  const int row0 = blockIdx.x * 2;
  if (expert < 0) {
    if (expert == -2 && tid < 2)
      output[group.anchor * rows + row0 + tid] = 0.0f;
    return;
  }
  const auto* weights = is_up ? up : gate;
  const int offset0 = (expert * rows + row0) * blocks_per_row;
  uint32_t slots[columns];
  int active = 0;
#pragma unroll
  for (int t = 0; t < columns; ++t) {
    slots[t] = group.slots[t];
    active += slots[t] != 0;
  }
  float sum[columns][2] = {};
  for (int kb = lane / (qi / vdr); kb < blocks_per_row; kb += blocks_per_iter) {
    const int kqs = vdr * (lane % (qi / vdr));
    if (reuse_weights && active > 1) {
      const lie::hip_dot::iq2_ordered::WeightFragment first(weights, offset0 + kb, kqs);
      const lie::hip_dot::iq2_ordered::WeightFragment second(weights, offset0 + blocks_per_row + kb, kqs);
#pragma unroll
      for (int t = 0; t < columns; ++t) {
        if (slots[t] == 0) continue;
        const auto* x = input + group.token[t] * (k / QK8_1) + kb * (QK_K / QK8_1);
        sum[t][0] += first.Dot(x, kqs);
        sum[t][1] += second.Dot(x, kqs);
      }
    } else {
#pragma unroll
      for (int t = 0; t < columns; ++t) {
        if (slots[t] == 0) continue;
        const auto* x = input + group.token[t] * (k / QK8_1) + kb * (QK_K / QK8_1);
#pragma unroll
        for (int r = 0; r < 2; ++r)
          sum[t][r] += vec_dot_iq2_xxs_q8_1(weights, x, offset0 + r * blocks_per_row + kb, kqs);
      }
    }
  }

  __shared__ float values[columns][2][2];
#pragma unroll
  for (int t = 0; t < columns; ++t) {
    if (slots[t] == 0) continue;
#pragma unroll
    for (int r = 0; r < 2; ++r)
      sum[t][r] = warp_reduce_sum<32>(sum[t][r]);
    if (lane < 2)
      values[t][is_up][lane] = isfinite(sum[t][lane]) ? sum[t][lane] : 0.0f;
  }
  __syncthreads();
  if (!is_up && lane < 2) {
#pragma unroll
    for (int t = 0; t < columns; ++t) {
      if (slots[t] == 0) continue;
      const float g = values[t][0][lane];
      const float u = values[t][1][lane];
      uint32_t bits = slots[t];
      while (bits) {
        const int slot = __ffs(static_cast<int>(bits)) - 1;
        output[(group.token[t] * experts_used + slot) * rows + row0 + lane] =
            (g * (1.0f / (1.0f + __expf(-g)))) * u;
        bits &= bits - 1;
      }
    }
  }
}
}
#endif

extern "C" int lie_hip_qwen_moe_iq2_cohort(const lie_qwen_gated_experts_request *r,
    const void *gate, const void *up, const float *input, const int32_t *ids,
    void *scratch, size_t scratch_bytes, float *out, void *opaque) {
#if LIE_QWEN_IQ2_COHORT_GFX1151
    using namespace lie::qwen_hip::moe_vector;
    lie_qwen_iq2_cohort_plan plan;
    if (!gate || !up || !input || !ids || !scratch || !out ||
        !lie_qwen_moe_iq2_cohort_plan_make(r, &plan) || scratch_bytes < plan.scratch.total_bytes)
        return -1;
    const auto stream = static_cast<hipStream_t>(opaque);
    const auto k = r->gate.k;
    const lie_qwen_q8_1_view view{k, plan.scratch.padded_k, k, k,
        static_cast<uint64_t>(k) * r->tokens, 1, r->tokens, 1};
    auto* groups = reinterpret_cast<int32_t*>(static_cast<char*>(scratch) + plan.scratch.q8_bytes);
    if (!lie_hip_qwen_quantize_q8_1_enqueue(input, scratch, &view, stream) ||
        hipGetLastError() != hipSuccess ||
        hipMemsetAsync(groups, 0, sizeof(*groups), stream) != hipSuccess)
        return -2;
    const auto& map = plan.grouping;
    hipLaunchKernelGGL(group_moe_batch, dim3(map.x, map.y, map.z), dim3(map.threads), 0,
                       stream, ids, groups, int(r->tokens), int(r->used));
    if (hipGetLastError() != hipSuccess)
        return -2;
    const auto& launch = plan.gate;
    hipLaunchKernelGGL((Iq2CrossSliceGate<true>), dim3(launch.x, launch.y, launch.z),
                       dim3(launch.threads), 0, stream,
                       static_cast<const block_iq2_xxs*>(gate), static_cast<const block_iq2_xxs*>(up),
                       static_cast<const block_q8_1*>(scratch), groups, out);
    return hipGetLastError() == hipSuccess ? 0 : -2;
#else
    (void)r; (void)gate; (void)up; (void)input; (void)ids; (void)scratch;
    (void)scratch_bytes; (void)out; (void)opaque;
    return -1;
#endif
}
