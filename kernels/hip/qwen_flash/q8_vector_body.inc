// SPDX-License-Identifier: MIT
// Original ggml/Gufo Q8 body; provenance: vector_math.hpp and qwen-q8-stage-port.json.
  constexpr int qi = QI8_0;
  constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  static_assert(row_waves == 1 || (ncols_dst == 1 && !has_gate &&
                token_waves == 1 && !ragged && !scatter && native));
  const int lane = token_waves * row_waves > 1 ? threadIdx.x % 32 : threadIdx.x;
  const int first_token = token_waves > 1 ? threadIdx.x / 32 * ncols_dst : 0;
  const int row = blockIdx.x * row_waves +
                  (row_waves > 1 ? threadIdx.x / 32 : 0);
  const block_q8_1* consumer_input = input;
  if constexpr (shared_input) {
    static_assert(ncols_dst == 1 && !has_gate && token_waves == 1 &&
                  !ragged && !scatter && native && row_waves == 8);
    // C17 admits only K2560. Copy all code/scale/sum bits without conversion.
    // All256 producer threads reach the barrier, before any row can return.
    __shared__ __attribute__((aligned(16))) std::uint32_t staged[720];
    static_assert(sizeof(staged) == 2880);
    for (unsigned i = threadIdx.x; i < sizeof(staged) / 4; i += 256) {
      std::uint32_t bits;
      __builtin_memcpy(&bits,
                       reinterpret_cast<const unsigned char*>(input) + i * 4, 4);
      __builtin_memcpy(reinterpret_cast<unsigned char*>(staged) + i * 4,
                       &bits, 4);
    }
    __syncthreads();
    consumer_input = reinterpret_cast<const block_q8_1*>(staged);
  }
  // The staged path's uniform barrier precedes this wave-uniform bound.
  if constexpr (row_waves > 1) { if (row >= nrows_x) return; }
  const int blocks_per_row = ncols_x / QK8_0;
  const int row_offset = row * blocks_per_row;
  const int kqs = vdr * (lane % (qi / vdr));
  float sum[ncols_dst] = {};
  float gate_sum[ncols_dst] = {};
#if defined(LIE_QWEN_Q8_FIXED6144_GROUP_LOOP)
  // K6144 gives exactly24 groups to every lane. Keep its original K sequence
  // while expressing the bound uniformly, without per-lane EXEC masking.
#pragma unroll 1
  for (int group = 0; group < 24; ++group) {
    const int kbx = lane / (qi / vdr) + group * blocks_per_iter;
#else
  for (int kbx = lane / (qi / vdr); kbx < blocks_per_row;
       kbx += blocks_per_iter) {
#endif
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
      // The last wave may contain fewer than eight inputs. Its inactive
      // columns reuse a valid row; their results are never stored.
      const int token =
          ragged ? min(first_token + j, int(valid_tokens) - 1) : first_token + j;
      sum[j] += vec_dot_q8_0_q8_1(
          weights, consumer_input + token * stride_col_y + kbx,
          row_offset + kbx, kqs);
      if constexpr (has_gate) {
        gate_sum[j] += vec_dot_q8_0_q8_1(gate, consumer_input + j * stride_col_y + kbx,
                                         row_offset + kbx, kqs);
      }
    }
  }
  if constexpr (scatter) {
    static_assert(token_waves == 1 && !ragged);
    constexpr int shift = 5 - ScatterLevels(ncols_dst);
    // Both reductions run on the full wave; only the stores are per lane.
    float value = scatter_reduce_sum(sum, lane);
    float gate_value = 0.0f;
    if constexpr (has_gate)
      gate_value = scatter_reduce_sum(gate_sum, lane);
    const int token = lane >> shift;
    if ((lane & ((1 << shift) - 1)) == 0 && token < ncols_dst) {
      if constexpr (has_gate)
        value *= ggml_hip_op_silu_single(gate_value);
      output[token * nrows_x + row] = value;
    }
    return;
  }
#pragma unroll
  for (int j = 0; j < ncols_dst; ++j) {
    sum[j] = reduce_sum<native,32>(sum[j]);
    if constexpr (has_gate)
      gate_sum[j] = reduce_sum<native,32>(gate_sum[j]);
    if (lane == 0 && (token_waves == 1 || first_token + j < valid_tokens)) {
      float value = sum[j];
      if constexpr (has_gate)
        value *= ggml_hip_op_silu_single(gate_sum[j]);
      output[(first_token + j) * nrows_x + row] = value;
    }
  }
