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
#ifndef LIE_HIP_QWEN_MOE_VECTOR_HPP
#define LIE_HIP_QWEN_MOE_VECTOR_HPP
#include "moe_dot.hpp"
#include "iq2_fragment.hpp"
namespace lie::qwen_hip::moe_vector {
typedef float (*vec_dot_q_hip_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_hip_t get_vec_dot_q_hip(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        default:                return 1;
    }
}

template<ggml_type type, int c_rows_per_block, bool gated = false>
__launch_bounds__(mmvq_moe_max_batch(type) * (gated ? 64 : 32),
                  1) static __global__
    void mul_mat_vec_q_moe(const void* __restrict__ weights,
                           const void* __restrict__ vy,
                           const int32_t* __restrict__ ids,
                           float* __restrict__ dst, const uint32_t ncols_x,
                           const uint32_t nrows_x, const uint32_t stride_row_x,
                           const uint32_t stride_col_y,
                           const uint32_t stride_col_dst,
                           const uint32_t stride_channel_x,
                           const uint32_t stride_channel_dst,
                           const uint32_t ncols_dst, const uint32_t ids_stride,
                           const void* __restrict__ up_weights = nullptr) {
  constexpr int qk = ggml_hip_type_traits<type>::qk;
  constexpr int qi = ggml_hip_type_traits<type>::qi;
  constexpr int vdr = get_vdr_mmvq(type);
  constexpr int warp_size = 32;

  constexpr vec_dot_q_hip_t vec_dot_q_hip = get_vec_dot_q_hip(type);

  const bool is_up = gated && threadIdx.y != 0;
  const uint32_t token_idx =
      gated ? 0 : blockIdx.z * blockDim.y + threadIdx.y;
  const void* vx = is_up ? up_weights : weights;
  const int row0 = c_rows_per_block * blockIdx.x;
  const int blocks_per_row_x = ncols_x / qk;
  constexpr int blocks_per_iter = vdr * warp_size / qi;

  const uint32_t channel_dst = blockIdx.y;

  if (token_idx >= ncols_dst) {
    return;
  }

  // Inactive experts still write zero to every output row. The expert ID
  // and its validity are uniform within a wave.
  const int32_t id_raw = ids[channel_dst + token_idx * ids_stride];
  const bool invalid_id = id_raw < 0;
  const uint32_t channel_x = invalid_id ? 0u : (uint32_t)id_raw;

  const block_q8_1* y = ((const block_q8_1*)vy) + token_idx * stride_col_y;
  uint32_t row_offsets[c_rows_per_block];
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        // A ragged tile reads the last valid row again for its unused lane.
        // Keep the bounds check out of the quantized dot-product loop.
        const uint32_t row = min(uint32_t(row0 + i), nrows_x - 1);
        row_offsets[i] = channel_x*stride_channel_x + row*stride_row_x;
    }

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); !invalid_id && kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_hip(vx, &y[kby], row_offsets[i] + kbx, kqs);
        }
    }

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
    }

    if constexpr (gated) {
      // Separate waves preserve each projection's original dot-product
      // grouping. Combining two accumulators in one wave lets fast-math
      // reassociate their shared input scales.
      __shared__ float values[2][c_rows_per_block];
      if (threadIdx.x < c_rows_per_block) {
        const float value = tmp[threadIdx.x];
        values[is_up][threadIdx.x] = isfinite(value) ? value : 0.0f;
      }
      __syncthreads();
      if (!is_up && threadIdx.x < c_rows_per_block &&
          uint32_t(row0 + threadIdx.x) < nrows_x) {
        const float g = values[0][threadIdx.x];
        const float u = values[1][threadIdx.x];
        dst[channel_dst * stride_channel_dst + row0 + threadIdx.x] =
            (g * (1.0f / (1.0f + __expf(-g)))) * u;
      }
      return;
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        const float value = tmp[threadIdx.x];
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] =
            isfinite(value) ? value : 0.0f;
    }
}

#if LIE_QWEN_MXFP4_ROWS4_GFX1151
// The Q8_1 activation and wave reduction match the original MXFP4 vector path.
__launch_bounds__(256) static __global__ void Mxfp4Plane128MoeVec(
    const std::uint8_t* __restrict__ weights, const block_q8_1* __restrict__ input,
    const int32_t* __restrict__ ids, float* __restrict__ output, uint32_t slots) {
    constexpr unsigned plane_rows = LIE_QWEN_MXFP4_PLANE_ROWS;
    constexpr unsigned m = LIE_QWEN_MXFP4_DOWN_M;
    constexpr unsigned blocks = LIE_QWEN_MXFP4_DOWN_K / 32;
    constexpr unsigned plane_bytes = plane_rows * blocks * 17;
    constexpr unsigned panel_bytes = plane_rows * 34;
    constexpr unsigned vdr = VDR_MXFP4_Q8_1_MMVQ;
    constexpr unsigned lanes_per_block = ggml_hip_type_traits<GGML_TYPE_MXFP4>::qi / vdr;
    static_assert(m % plane_rows == 0 && plane_rows % 4 == 0 && blocks % 2 == 0);
    static_assert(plane_bytes * (m / plane_rows) * LIE_QWEN_MXFP4_DOWN_EXPERTS ==
                  LIE_QWEN_MXFP4_DOWN_BYTES);
    const unsigned slot = blockIdx.z * blockDim.y + threadIdx.y;
    if (slot >= slots)
        return;
    const int expert = ids[slot];
    const unsigned row = blockIdx.x * 4;
    const unsigned lane = threadIdx.x;
    float totals[4] = {};
    if (expert >= 0) {
        const auto* y = input + slot * 32;
        const auto* plane = weights + (static_cast<unsigned>(expert) * (m / plane_rows) +
                                      row / plane_rows) * plane_bytes;
        const unsigned local_row = row % plane_rows;
        const unsigned kqs = vdr * (lane % lanes_per_block);
        for (unsigned kbx = lane / lanes_per_block; kbx < blocks; kbx += 32 / lanes_per_block) {
            const auto* panel = plane + (kbx / 2) * panel_bytes;
            const auto* codes = panel + (kbx % 2) * (plane_rows * 16) + local_row * 16;
            const auto* scales = panel + plane_rows * 32 + local_row * 2 + kbx % 2;
            const auto* q8 = reinterpret_cast<const int*>(y[kbx].qs) + kqs;
#pragma unroll
            for (unsigned r = 0; r < 4; ++r) {
                int sum = 0;
#pragma unroll
                for (unsigned i = 0; i < vdr; ++i) {
                    int bits;
                    const auto* ptr = codes + r * 16 + (kqs + i) * 4;
                    __builtin_memcpy(&bits, __builtin_assume_aligned(ptr, 4), sizeof(bits));
                    const auto dot = ::lie::hip_dot::get_int_from_table_16(bits,
                                                                          ::lie::hip_dot::kvalues_mxfp4);
                    sum = ggml_hip_dp4a(dot.x, q8[i], sum);
                    sum = ggml_hip_dp4a(dot.y, q8[i + 4], sum);
                }
                const float scale = ::lie::hip_dot::ggml_hip_e8m0_to_fp32(scales[r * 2]) *
                                    0.5f * __low2float(y[kbx].ds);
                totals[r] += scale * sum;
            }
        }
    }
#pragma unroll
    for (auto& total : totals)
        total = warp_reduce_sum<32>(total);
    if (lane < 4) {
        const float value = totals[lane];
        output[slot * m + row + lane] = isfinite(value) ? value : 0.0f;
    }
}
#endif

// Keep one anchor per expert and a slot mask for each token. Duplicate
// experts share their weights; inactive slots still get explicit zeroes.
static __global__ void group_moe_slots(const int32_t* ids, int32_t* groups,
                                       int tokens, int experts_used) {
  const int anchor = blockIdx.x * blockDim.x + threadIdx.x;
  if (anchor >= tokens * experts_used)
    return;
  const int expert = ids[anchor];
  int32_t* group = groups + anchor * (tokens + 1);
  group[0] = -1;
  if (expert < 0) {
    group[0] = -2;
    return;
  }
  for (int i = 0; i < anchor; ++i)
    if (ids[i] == expert)
      return;
  group[0] = expert;
  for (int t = 0; t < tokens; ++t) {
    uint32_t slots = 0;
    for (int j = 0; j < experts_used; ++j)
      if (ids[t * experts_used + j] == expert)
        slots |= uint32_t{1} << j;
    group[t + 1] = static_cast<int32_t>(slots);
  }
}


// Match the scalar Q4_K carry: add the scaled dot term before
// subtracting the scaled minimum term from that rounded accumulator.
static __device__ __forceinline__ float q4_grouped_accumulate(
    const Q4MoeFragment& w, const block_q8_1* x, int iqs, float previous) {
  const int offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
  const auto* scales = reinterpret_cast<const uint8_t*>(w.aux);
  float sum_d = 0.0F, sum_m = 0.0F;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const auto& block = x[offset + i];
    const auto* q = reinterpret_cast<const int*>(block.qs) + ((iqs / 2) % 4);
    const int v0 = (w.v[0] >> (4*i)) & 0x0F0F0F0F;
    const int v1 = (w.v[1] >> (4*i)) & 0x0F0F0F0F;
    const int dot = ggml_hip_dp4a(v1, q[4], ggml_hip_dp4a(v0, q[0], 0));
    const int sum = ggml_hip_dp4a(0x01010101, q[4], ggml_hip_dp4a(0x01010101, q[0], 0));
    const float d = __low2float(block.ds);
    sum_d = __builtin_fmaf(d, static_cast<float>(dot * scales[i]), sum_d);
    sum_m = __builtin_fmaf(d, static_cast<float>(sum * scales[i + 2]), sum_m);
  }
  float with_dot = __builtin_fmaf(__low2float(w.dm), sum_d, previous);
  asm volatile("" : "+v"(with_dot));
  return __builtin_fmaf(-__high2float(w.dm), sum_m, with_dot);
}

template<ggml_type type, int tokens, bool single_request, bool reuse_iq2, bool ordered_q4 = false>
static __device__ __forceinline__
    void grouped_moe_body(const void* __restrict__ gate,
                                 const void* __restrict__ up,
                                 const block_q8_1* __restrict__ input,
                                 const int32_t* __restrict__ groups,
                                 float* __restrict__ output, int k, int rows,
                                 int experts_used, int input_stride) {
  constexpr int qk = ggml_hip_type_traits<type>::qk;
  constexpr int qi = ggml_hip_type_traits<type>::qi;
  constexpr int vdr = get_vdr_mmvq(type);
  constexpr int blocks_per_iter = vdr * 32 / qi;
  constexpr auto dot = get_vec_dot_q_hip(type);
  const int anchor = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const bool is_up = tid >= 32;
  const int row0 = blockIdx.x * 2;
  const int32_t* group = groups + anchor * (tokens + 1);
  const int expert = group[0];
  if (expert < 0) {
    if (!single_request && expert == -2 && tid < 2 && row0 + tid < rows)
      output[anchor * rows + row0 + tid] = 0.0f;
    return;
  }

  constexpr bool split = type == GGML_TYPE_Q4_K && tokens >= 3;
  constexpr int columns = single_request ? 1 : tokens;
  int token = 0;
  if constexpr (split) {
    int active = 0;
#pragma unroll
    for (int t = 0; t < tokens; ++t) {
      if (group[t + 1] != 0) {
        ++active;
        token = t;
      }
    }
    if (single_request ? active != 1 : active <= 1)
      return;
  }
  const void* weights = is_up ? up : gate;
  const int blocks_per_row = k / qk;
  uint32_t slots[columns];
#pragma unroll
  for (int t = 0; t < columns; ++t)
    slots[t] = static_cast<uint32_t>(group[(single_request ? token : t) + 1]);
  int active_rows = 0;
  if constexpr (reuse_iq2) {
    static_assert(type == GGML_TYPE_IQ2_XXS && !single_request);
#pragma unroll
    for (int t = 0; t < columns; ++t)
      active_rows += slots[t] != 0;
  }
  float sum[columns][2] = {};
  for (int kb = lane / (qi / vdr); kb < blocks_per_row; kb += blocks_per_iter) {
    const int kqs = vdr * (lane % (qi / vdr));
    if constexpr (split && !single_request) {
      const Q4MoeFragment w0(
          weights, (expert * rows + row0) * blocks_per_row + kb, kqs);
      const Q4MoeFragment w1(
          weights, (expert * rows + min(row0 + 1, rows - 1)) * blocks_per_row + kb,
          kqs);
#pragma unroll
      for (int t = 0; t < columns; ++t) {
        if (slots[t] == 0)
          continue;
        const auto* x = input + t * input_stride + kb * (qk / QK8_1);
        if constexpr (ordered_q4) {
          sum[t][0] = q4_grouped_accumulate(w0, x, kqs, sum[t][0]);
          sum[t][1] = q4_grouped_accumulate(w1, x, kqs, sum[t][1]);
        } else {
          sum[t][0] += w0.Dot(x, kqs);
          sum[t][1] += w1.Dot(x, kqs);
        }
      }
    } else if constexpr (ordered_q4) {
#pragma unroll
      for (int t = 0; t < columns; ++t) {
        if (slots[t] == 0) continue;
        const auto* x = input +
            (single_request ? token : t) * input_stride + kb * (qk / QK8_1);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const auto row = min(row0 + r, rows - 1);
          const Q4MoeFragment w(weights, (expert * rows + row) * blocks_per_row + kb, kqs);
          sum[t][r] = q4_grouped_accumulate(w, x, kqs, sum[t][r]);
        }
      }
    } else if (reuse_iq2 && active_rows > 1) {
      const lie::hip_dot::iq2_ordered::WeightFragment w0(
          weights, (expert * rows + row0) * blocks_per_row + kb, kqs);
      const lie::hip_dot::iq2_ordered::WeightFragment w1(
          weights, (expert * rows + min(row0 + 1, rows - 1)) * blocks_per_row + kb,
          kqs);
#pragma unroll
      for (int t = 0; t < columns; ++t) {
        if (slots[t] == 0)
          continue;
        const auto* x = input + t * input_stride + kb * (qk / QK8_1);
        sum[t][0] += w0.Dot(x, kqs);
        sum[t][1] += w1.Dot(x, kqs);
      }
    } else {
#pragma unroll
      for (int t = 0; t < columns; ++t) {
        if (slots[t] == 0)
          continue;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const auto* x = input + (single_request ? token : t) * input_stride +
                          kb * (qk / QK8_1);
          const int block = (expert * rows + min(row0 + r, rows - 1)) * blocks_per_row + kb;
#if defined(__gfx1150__)
          if constexpr (type == GGML_TYPE_Q5_K)
            sum[t][r] = lie::hip_dot::q5_K_q8_1_accumulate<true>(
                weights, x, block, kqs, sum[t][r]);
          else
#endif
            sum[t][r] += dot(weights, x, block, kqs);
        }
      }
    }
  }

  // Gate and up stay in separate waves to retain the scalar projection's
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
        output[((single_request ? token : t) * experts_used + slot) * rows +
               row0 + lane] =
            (g * (1.0f / (1.0f + __expf(-g)))) * u;
        bits &= bits - 1;
      }
    }
  }
}

template<ggml_type type, int tokens, bool single_request = false, bool ordered_q4 = false>
__launch_bounds__(64) static __global__
void mul_mat_vec_moe_grouped(const void* __restrict__ gate, const void* __restrict__ up,
                            const block_q8_1* __restrict__ input,
                            const int32_t* __restrict__ groups, float* __restrict__ output,
                            int k, int rows, int experts_used, int input_stride) {
  grouped_moe_body<type, tokens, single_request, false, ordered_q4>(
      gate, up, input, groups, output, k, rows, experts_used, input_stride);
}

template<int tokens>
__launch_bounds__(64) static __global__
void mul_mat_vec_iq2_fragment_grouped(const void* __restrict__ gate,
                                     const void* __restrict__ up,
                                     const block_q8_1* __restrict__ input,
                                     const int32_t* __restrict__ groups,
                                     float* __restrict__ output, int k, int rows,
                                     int experts_used, int input_stride) {
  grouped_moe_body<GGML_TYPE_IQ2_XXS, tokens, false, true>(
      gate, up, input, groups, output, k, rows, experts_used, input_stride);
}

// Group equal experts across the complete request batch. Each distinct token
// appears once; its mask retains duplicate output slots. The append order
// affects scheduling only: no two groups write the same output element.
static __global__ void group_moe_batch(const int32_t* ids, int32_t* storage,
                                       int tokens, int experts_used) {
  const int anchor = blockIdx.x * blockDim.x + threadIdx.x;
  if (anchor >= tokens * experts_used)
    return;
  const int expert = ids[anchor];
  const int first = anchor / experts_used;
  auto* groups = reinterpret_cast<MoeBatchGroup*>(storage + 1);
  if (expert < 0) {
    auto& group = groups[atomicAdd(storage, 1)];
    group.expert = -2;
    group.anchor = anchor;
    return;
  }
  for (int j = 0; j < anchor % experts_used; ++j)
    if (ids[first * experts_used + j] == expert)
      return;
  int before = 0;
  for (int t = 0; t < first; ++t) {
    bool found = false;
    for (int j = 0; j < experts_used; ++j)
      found |= ids[t * experts_used + j] == expert;
    before += found;
  }
  if (before % MMVQ_MAX_BATCH_SIZE != 0)
    return;
  auto& group = groups[atomicAdd(storage, 1)];
  group.expert = expert;
  group.anchor = anchor;
  int count = 0;
  for (int t = first; t < tokens && count < MMVQ_MAX_BATCH_SIZE; ++t) {
    uint32_t mask = 0;
    for (int j = 0; j < experts_used; ++j)
      if (ids[t * experts_used + j] == expert)
        mask |= uint32_t{1} << j;
    if (mask) {
      group.token[count] = t;
      group.slots[count++] = mask;
    }
  }
  for (; count < MMVQ_MAX_BATCH_SIZE; ++count) {
    group.token[count] = 0;
    group.slots[count] = 0;
  }
}



template<ggml_type type, int c_rows_per_block, bool gated = false>
__launch_bounds__(mmvq_moe_max_batch(type) * (gated ? 64 : 32),
                  1) static __global__
    void Q2DownRowsKernel(const void* __restrict__ weights,
                          const void* __restrict__ vy,
                          const int32_t* __restrict__ ids,
                          float* __restrict__ dst, const uint32_t ncols_x,
                          const uint32_t nrows_x, const uint32_t stride_row_x,
                          const uint32_t stride_col_y,
                          const uint32_t stride_col_dst,
                          const uint32_t stride_channel_x,
                          const uint32_t stride_channel_dst,
                          const uint32_t ncols_dst, const uint32_t ids_stride,
                          const void* __restrict__ up_weights = nullptr) {
  constexpr int qk = ggml_hip_type_traits<type>::qk;
  constexpr int qi = ggml_hip_type_traits<type>::qi;
  constexpr int vdr = get_vdr_mmvq(type);
  constexpr int warp_size = 32;

  constexpr vec_dot_q_hip_t vec_dot_q_hip = get_vec_dot_q_hip(type);

  const bool is_up = gated && threadIdx.y != 0;
  const uint32_t token_idx = gated ? 0 : blockIdx.z * blockDim.y + threadIdx.y;
  const void* vx = is_up ? up_weights : weights;
  const int row0 = c_rows_per_block * blockIdx.x;
  const int blocks_per_row_x = ncols_x / qk;
  constexpr int blocks_per_iter = vdr * warp_size / qi;

  const uint32_t channel_dst = blockIdx.y;

  if (token_idx >= ncols_dst) {
    return;
  }

  // Inactive experts still write zero to every output row. The expert ID
  // and its validity are uniform within a wave.
  const int32_t id_raw = ids[channel_dst + token_idx * ids_stride];
  const bool invalid_id = id_raw < 0;
  const uint32_t channel_x = invalid_id ? 0u : (uint32_t)id_raw;

  const block_q8_1* y = ((const block_q8_1*)vy) + token_idx * stride_col_y;
  uint32_t row_offsets[c_rows_per_block];
#pragma unroll
  for (int i = 0; i < c_rows_per_block; ++i) {
    // A ragged tile reads the last valid row again for its unused lane.
    // Keep the bounds check out of the quantized dot-product loop.
    const uint32_t row = min(uint32_t(row0 + i), nrows_x - 1);
    row_offsets[i] = channel_x * stride_channel_x + row * stride_row_x;
  }

  // partial sum for each thread
  float tmp[c_rows_per_block] = {0.0f};

  for (int kbx = threadIdx.x / (qi / vdr);
       !invalid_id && kbx < blocks_per_row_x; kbx += blocks_per_iter) {
    const int kby = kbx * (qk / QK8_1);
    const int kqs = vdr * (threadIdx.x % (qi / vdr));

#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
      tmp[i] += vec_dot_q_hip(vx, &y[kby], row_offsets[i] + kbx, kqs);
    }
  }

  // Warp-level reduction only - no shared memory needed
#pragma unroll
  for (int i = 0; i < c_rows_per_block; ++i) {
    tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
  }

  if constexpr (gated) {
    // Separate waves preserve each projection's original dot-product
    // grouping. Combining two accumulators in one wave lets fast-math
    // reassociate their shared input scales.
    __shared__ float values[2][c_rows_per_block];
    if (threadIdx.x < c_rows_per_block) {
      const float value = tmp[threadIdx.x];
      values[is_up][threadIdx.x] = isfinite(value) ? value : 0.0f;
    }
    __syncthreads();
    if (!is_up && threadIdx.x < c_rows_per_block &&
        uint32_t(row0 + threadIdx.x) < nrows_x) {
      const float g = values[0][threadIdx.x];
      const float u = values[1][threadIdx.x];
      dst[channel_dst * stride_channel_dst + row0 + threadIdx.x] =
          (g * (1.0f / (1.0f + __expf(-g)))) * u;
    }
    return;
  }

  // Write results
  if (threadIdx.x < c_rows_per_block &&
      (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
    const float value = tmp[threadIdx.x];
    dst[channel_dst * stride_channel_dst + token_idx * stride_col_dst + row0 +
        threadIdx.x] = isfinite(value) ? value : 0.0f;
  }
}

}
#endif
