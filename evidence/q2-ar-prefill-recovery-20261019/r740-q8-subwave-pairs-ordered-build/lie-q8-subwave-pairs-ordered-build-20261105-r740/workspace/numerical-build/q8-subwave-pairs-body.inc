// SPDX-License-Identifier: MIT
// Copyright (c) 2023-2026 ggml authors; Gufo/Synapse adaptations.
// Shared native lane/block/FMA order; includer supplies steps and ncols_x.
  constexpr int qi = QI8_0;
  constexpr int vdr = VDR_Q8_0_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int physical_lane = threadIdx.x;
  const int lane = lie_q8_subwave_coordinate(physical_lane, 0u, 0u).logical_lane;
  const int row = blockIdx.x * 2 +
      lie_q8_subwave_coordinate(physical_lane, 0u, 0u).row_in_pair;
  const int blocks_per_row = ncols_x / QK8_0;
  const block_q8_0* bx =
      static_cast<const block_q8_0*>(weights) + row * blocks_per_row;
  const int kqs = vdr * (lane % (qi / vdr));
  float sum[2] = {};
  for (int kb = lane / (qi / vdr); kb < blocks_per_row;
       kb += steps * blocks_per_iter) {
    int v[steps][2][vdr];
    int u[steps][2][vdr];
    half d0[steps];
    half d1[steps];
#pragma unroll
    for (int s = 0; s < steps; ++s) {
      const block_q8_0* w = bx + kb + s * blocks_per_iter;
      const block_q8_1* y = input + kb + s * blocks_per_iter;
#pragma unroll
      for (int part = 0; part < 2; ++part) {
#pragma unroll
        for (int i = 0; i < vdr; ++i) {
          v[s][part][i] = get_int_b2(w->qs, kqs + part * vdr + i);
          u[s][part][i] = get_int_b4(y->qs, kqs + part * vdr + i);
        }
      }
      d0[s] = w->d;
      d1[s] = __low2half(y->ds);
    }
#pragma unroll
    for (int s = 0; s < steps; ++s) {
      for (int part = 0; part < 2; ++part) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < vdr; ++i)
          sumi = ggml_hip_dp4a(v[s][part][i], u[s][part][i], sumi);
        const float p =
            Q8Materialize(__half2float(d0[s]) * static_cast<float>(sumi));
        sum[part] = Q8Materialize(__builtin_fmaf(p, __half2float(d1[s]), sum[part]));
      }
    }
  }
  const float low = Q8Materialize(native_q8::warp_reduce_sum<16>(sum[0]));
  const float high = Q8Materialize(native_q8::warp_reduce_sum<16>(sum[1]));
  if ((physical_lane & 15) == 0)
    output[row] = Q8Materialize(low + high);
