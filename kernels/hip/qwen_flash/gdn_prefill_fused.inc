// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Gufo #895, a6c53a62736cb634c881cedc8b708ca739c0cbb9.
// Included inside lie::qwen_hip::recurrent after the common epilogue.
// Two-row LDS reuse adapted from mikealanni/gufo f450218743bc (MIT).
/// Prefill Gated DeltaNet of one value head per block over convolved rows:
/// the q/k norms and gates, the row-split recurrence and the epilogue in one
/// launch, each value by the expressions the separate kernels used, so the
/// recurrent state and every row still depend only on preceding tokens.
///
/// Recurrence: four lanes own the 32-key slices of a row, eight row groups
/// share a wave and each lane carries kGdnRows state rows; eight waves cover
/// the head's 128 rows. A token's q/k slices are read from LDS once per lane
/// and applied to both rows. The DPP reduction follows the split control.
///
/// Windows of four tokens pass through LDS slots; loads run three windows
/// ahead (the conv output is far larger than the caches). Every thread issues
/// the same three loads per window, so the compiler's in-order wait for a
/// window's registers does not also drain the later windows' loads: waves
/// 0-3 load one token's q and k (lane l: float4 l), whose norms and q.k they
/// reduce at commit; waves 4-7 one token's v rows and z; every lane a gate,
/// which lanes 0 and 1 of the v waves keep. The finished rows of a window
/// wait in LDS for the epilogue, which waves 0-3 run after even windows and
/// 4-7 after odd ones (wave w takes token w % 4).
#ifndef LIE_GDN_PREFILL_PANEL16
constexpr int kGdnPrefillWaves = 8;
constexpr int kGdnPrefillWindow = 4;

static __device__ __forceinline__ float GdnPrefillRounded(float value) {
  asm("" : "+v"(value));
  return value;
}

#endif
__launch_bounds__(kGdnPrefillWaves * 32) __global__
#if defined(LIE_GDN_PREFILL_BOUNDARY)
    void GdnPrefillBoundary2048Panel16Kernel(const float* conv_out, const float* alpha_beta,
#elif defined(LIE_GDN_PREFILL_PANEL16)
    void GdnPrefillFull2048Panel16Kernel(const float* conv_out, const float* alpha_beta,
#else
    void GdnPrefillFusedHalfKernel(const float* conv_out, const float* alpha_beta,
#endif
                                   const float* a, const float* dt, const float* z,
                                   std::uint32_t z_stride, const float* norm_w,
#ifdef LIE_GDN_PREFILL_PANEL16
                                   float* state, __half* out_half, std::uint32_t,
#else
                                   float* state, __half* out_half, std::uint32_t n_tokens,
#endif
                                   std::uint32_t k_heads, std::uint32_t v_heads,
                                   float eps
#ifdef LIE_GDN_PREFILL_BOUNDARY
                                   , const float* raw, const float* taps, const float* history
#endif
                                   ) {
#ifdef LIE_GDN_PREFILL_PANEL16
  constexpr unsigned PanelTokens = 16;
  constexpr std::uint32_t n_tokens = 2048;
#endif
  constexpr int kRows = 2;
  constexpr int kWaves = kGdnPrefillWaves;
  constexpr int d = kGdnDim;
  constexpr int kKeysPerLane = 32;
  constexpr int kVec = kKeysPerLane / 4;
  constexpr int kLanesPerRow = d / kKeysPerLane;
  constexpr int kRowsPerWave = (32 / kLanesPerRow) * kRows;
  constexpr int kW = kGdnPrefillWindow;
  constexpr int kAhead = kGdnWindowsAhead;
  static_assert(kRowsPerWave * kWaves == d, "one head per block");
  static_assert(2 * kW == kWaves, "one load wave per token for q/k and v");
  static_assert(d == 32 * 4, "one float4 of q, k, v or z per lane and token");
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int segment = lane % kLanesPerRow;
  const int row_group = lane / kLanesPerRow;
  const int kh = h % k_heads;
  const int vec0 = segment * kVec;
  const int channels = 2 * k_heads * d + v_heads * d;
  const int last = static_cast<int>(n_tokens) - 1;
  const int n_windows = (static_cast<int>(n_tokens) + kW - 1) / kW;

  // Row rr of this lane within the head.
  const auto row_local = [&](int rr) {
    return wave * kRowsPerWave + rr * (32 / kLanesPerRow) + row_group;
  };

  // q and k rows, the head's v rows and the three scales and two gates per
  // token in two window slots; the raw output rows in two, and z in three:
  // a window's z is committed with it, while the previous window's epilogue
  // may still read its own.
  __shared__ float4 s_qk[2][2][kW][d / 4];
  __shared__ float4 s_v[2][kW][d / 4];
  __shared__ float s_misc[2][kW][5];
  __shared__ float s_o[2][kW][d];
  __shared__ float4 s_z[3][kW][d / 4];

  float4 s[kRows][kVec];
#pragma unroll
  for (int rr = 0; rr < kRows; ++rr) {
    const auto* state4 = reinterpret_cast<const float4*>(
        state + (static_cast<std::size_t>(h) * d + row_local(rr)) * d);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      s[rr][i] = state4[vec0 + i];
    }
  }

  const bool qk_wave = wave < kW;
  const int load_token = wave % kW;
  // q or v, then k or z: float4 `lane` of the token's rows.
  const float* src0 =
      conv_out + (qk_wave ? kh * d : (2 * k_heads + h) * d) + lane * 4;
  const float* src1 = qk_wave ? src0 + k_heads * d : z + h * d + lane * 4;
  const std::size_t stride1 = qk_wave ? channels : z_stride;
  // Even lanes load alpha, odd lanes beta.
  const float* gate_src = alpha_beta + h + (lane % 2 == 1 ? v_heads : 0);
  const float a_h = a[h];
  const float dt_h = dt[h];
  // A token's 32 q/k float4 are stored [i][segment] so the four segments of
  // a row's lanes read adjacent 16-byte chunks.
  const int qk_slot = ((lane % kVec) * kLanesPerRow) + (lane / kVec);

  struct Window {
    float4 x0;
    float4 x1;
    float gate;
  };
  Window r0;
  Window r1;
  Window r2;
#ifdef LIE_GDN_PREFILL_BOUNDARY
  constexpr unsigned raw_stride = 16384;
  constexpr unsigned tile_tokens = 32;
  // The packed projection leaves the first three rows of each tile raw.
  const auto load_boundary = [&](const float* source, unsigned token) {
    const unsigned channel = static_cast<unsigned>(source - conv_out);
    float4 rows[4];
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
      const int row = static_cast<int>(token) - 3 + tap;
      const float* ptr = row < 0 ? history + (row + 3) * channels
                                : raw + static_cast<std::size_t>(row) * raw_stride;
      rows[tap] = *reinterpret_cast<const float4*>(ptr + channel);
    }
    const auto* weights = reinterpret_cast<const float4*>(taps + channel * 4);
    using scalar::SsmConv4Value;
    return float4{SsmConv4Value(weights[0], rows[0].x, rows[1].x, rows[2].x, rows[3].x),
                  SsmConv4Value(weights[1], rows[0].y, rows[1].y, rows[2].y, rows[3].y),
                  SsmConv4Value(weights[2], rows[0].z, rows[1].z, rows[2].z, rows[3].z),
                  SsmConv4Value(weights[3], rows[0].w, rows[1].w, rows[2].w, rows[3].w)};
  };
#endif
  // Past the last token the rows are clamped to it and never used.
  const auto load_window = [&](int w, Window& r) {
    const auto t = static_cast<std::size_t>(min((w * kW) + load_token, last));
#ifdef LIE_GDN_PREFILL_BOUNDARY
    if (t % tile_tokens < 3) {
      r.x0 = load_boundary(src0, t);
      r.x1 = qk_wave ? load_boundary(src1, t)
                     : *reinterpret_cast<const float4*>(src1 + t * stride1);
    } else
#endif
    {
      r.x0 = *reinterpret_cast<const float4*>(src0 + t * channels);
      r.x1 = *reinterpret_cast<const float4*>(src1 + t * stride1);
    }
    r.gate = gate_src[t * 2 * v_heads];
  };
  const auto commit_window = [&](const Window& r, int lds, int zslot) {
    if (qk_wave) {
      const float4 q4 = r.x0;
      const float4 k4 = r.x1;
      s_qk[lds][0][load_token][qk_slot] = q4;
      s_qk[lds][1][load_token][qk_slot] = k4;
      // The products and sums of the former standalone norm kernel, spelled
      // out: inlined here, fast-math reassociated them (and added eps before
      // the last butterfly step).
      const auto dot4 = [](float4 x, float4 y) {
        return GdnPrefillRounded(__builtin_fmaf(
            x.w, y.w,
            __builtin_fmaf(x.z, y.z, __builtin_fmaf(x.y, y.y, x.x * y.x))));
      };
      float qs = dot4(q4, q4);
      float ks = dot4(k4, k4);
      float kq = dot4(k4, q4);
#pragma unroll
      for (unsigned offset = 16; offset > 0; offset >>= 1) {
        qs = GdnPrefillRounded(qs + __shfl_xor(qs, offset, 32));
        ks = GdnPrefillRounded(ks + __shfl_xor(ks, offset, 32));
        kq = GdnPrefillRounded(kq + __shfl_xor(kq, offset, 32));
      }
      if (lane == 0) {
        s_misc[lds][load_token][0] = rsqrtf(ks + eps);
        s_misc[lds][load_token][1] =
            rsqrtf(qs + eps) * rsqrtf(static_cast<float>(d));
        s_misc[lds][load_token][2] = kq;
      }
    } else {
      s_v[lds][load_token][lane] = r.x0;
      s_z[zslot][load_token][lane] = r.x1;
      if (lane == 0) {
        s_misc[lds][load_token][3] = __expf(a_h * SoftplusF(r.gate + dt_h));
      } else if (lane == 1) {
        s_misc[lds][load_token][4] = SigmoidF(r.gate);
      }
    }
  };

  const int epilogue_group = wave / kW;
#ifdef LIE_GDN_PREFILL_PANEL16
  // Each epilogue reuses the same four weights per lane.
  float norm_lane[d / 32];
#pragma unroll
  for (int row = 0; row < d / 32; ++row)
    norm_lane[row] = norm_w[row * 32 + lane];
#endif
  const auto epilogue = [&](int w, int zslot) {
    const int t = (w * kW) + load_token;
    if (t >= static_cast<int>(n_tokens)) {
      return;
    }
    const auto* zrow = reinterpret_cast<const float*>(s_z[zslot][load_token]);
    const float* src = s_o[w & 1][load_token];
    const std::size_t row = static_cast<std::size_t>(t) * v_heads + h;
    float* out = nullptr;
    void* out_q8 = nullptr;
#define LIE_GDN_FULL_HEAD 1
#include "gdn_epilogue_body.inc"
#undef LIE_GDN_FULL_HEAD
  };
  // Only LDS needs ordering at the window barriers; a full __syncthreads
  // would also drain the loads still in flight for later windows.
  const auto lds_barrier = [] {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
  };

  load_window(0, r0);
  load_window(1, r1);
  load_window(2, r2);
  commit_window(r0, 0, 0);
  lds_barrier();
  // Window w = 3m + k: `cur` held it (committed already) and takes window
  // w + 3; `next` holds window w + 1, committed after this window's tokens.
  const auto window = [&](int w, int k, Window& cur, const Window& next) {
    if (w >= n_windows) {
      return;
    }
    const int lds = w & 1;
    load_window(w + kAhead, cur);
    const int t_end = min(kW, static_cast<int>(n_tokens) - (w * kW));
    for (int tl = 0; tl < t_end; ++tl) {
      const float4* q4 = s_qk[lds][0][tl];
      const float4* k4 = s_qk[lds][1][tl];
      // Wave-uniform: from an SGPR, the decays pair into dual issues.
      const float decay = __builtin_bit_cast(
          float, __builtin_amdgcn_readfirstlane(
                     __builtin_bit_cast(int, s_misc[lds][tl][3])));
      float u[kRows];
      float p[kRows];
      float4 kc[kVec];
      // Each row's u and p are one sequential FMA chain over its 32 keys in
      // natural order, the first term a plain product: the order the
      // single-row kernel compiled to, written out so it cannot change.
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const float4 qv = q4[(i * kLanesPerRow) + segment];
        kc[i] = k4[(i * kLanesPerRow) + segment];
#pragma unroll
        for (int rr = 0; rr < kRows; ++rr) {
          s[rr][i].x *= decay;
          s[rr][i].y *= decay;
          s[rr][i].z *= decay;
          s[rr][i].w *= decay;
          if (i == 0) {
            u[rr] = s[rr][i].x * kc[i].x;
            p[rr] = s[rr][i].x * qv.x;
          } else {
            u[rr] = __builtin_fmaf(s[rr][i].x, kc[i].x, u[rr]);
            p[rr] = __builtin_fmaf(s[rr][i].x, qv.x, p[rr]);
          }
          u[rr] = __builtin_fmaf(s[rr][i].y, kc[i].y, u[rr]);
          p[rr] = __builtin_fmaf(s[rr][i].y, qv.y, p[rr]);
          u[rr] = __builtin_fmaf(s[rr][i].z, kc[i].z, u[rr]);
          p[rr] = __builtin_fmaf(s[rr][i].z, qv.z, p[rr]);
          u[rr] = __builtin_fmaf(s[rr][i].w, kc[i].w, u[rr]);
          p[rr] = __builtin_fmaf(s[rr][i].w, qv.w, p[rr]);
        }
      }
      const float inv_k = s_misc[lds][tl][0];
      const float q_scale = s_misc[lds][tl][1];
      const float kq = s_misc[lds][tl][2];
      const float beta = s_misc[lds][tl][4];
#pragma unroll
      for (int rr = 0; rr < kRows; ++rr) {
        GdnRowReduce(u[rr], p[rr]);
        const int row = row_local(rr);
        const float v = reinterpret_cast<const float*>(s_v[lds][tl])[row];
        // (v - u * inv_k) * beta with the product fused into the subtract.
        float delta = __builtin_fmaf(-u[rr], inv_k, v) * beta;
        // Keeps fast-math from folding beta * inv_k across the two products.
        asm volatile("" : "+v"(delta));
        const float update = delta * inv_k;
        if (segment == 0) {
          s_o[lds][tl][row] = __builtin_fmaf(kq, update, p[rr]) * q_scale;
        }
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          s[rr][i].x = __builtin_fmaf(update, kc[i].x, s[rr][i].x);
          s[rr][i].y = __builtin_fmaf(update, kc[i].y, s[rr][i].y);
          s[rr][i].z = __builtin_fmaf(update, kc[i].z, s[rr][i].z);
          s[rr][i].w = __builtin_fmaf(update, kc[i].w, s[rr][i].w);
        }
      }
    }
    // The other q/k/v slot was last read one window ago (before the
    // previous barrier), so window w + 1 goes in without a second barrier.
    // Its output rows were read by the previous window's epilogue, which
    // finished before this window started.
    if (w + 1 < n_windows) {
      commit_window(next, lds ^ 1, (k + 1) % 3);
    }
    lds_barrier();
    if (epilogue_group == lds) {
      epilogue(w, k);
    }
  };
  for (int w = 0; w < n_windows; w += kAhead) {
    window(w, 0, r0, r1);
    window(w + 1, 1, r1, r2);
    window(w + 2, 2, r2, r0);
  }
#pragma unroll
  for (int rr = 0; rr < kRows; ++rr) {
    auto* state4 = reinterpret_cast<float4*>(
        state + (static_cast<std::size_t>(h) * d + row_local(rr)) * d);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      state4[vec0 + i] = s[rr][i];
    }
  }
}
