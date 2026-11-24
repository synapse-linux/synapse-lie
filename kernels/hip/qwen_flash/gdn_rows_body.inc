// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// LIE_GDN_FULL_HEAD=0 retains the qualified split-row recurrence.
  constexpr int d = kGdnDim;
  constexpr int kKeysPerLane = 32;
  constexpr int kVec = kKeysPerLane / 4;
  constexpr int kLanesPerRow = d / kKeysPerLane;
  constexpr int kRowsPerWave = 32 / kLanesPerRow;
  constexpr int kBlockThreads = LIE_GDN_FULL_HEAD ? 512 : 256;
  constexpr int kRowsPerBlock = kRowsPerWave * (kBlockThreads / 32);
  static_assert(kW == 4 || kW == 8, "qualified delivery geometries only");
  constexpr int kLoads = kW / 4;
  static_assert(kW * (d / 4) * 2 == 256 * kLoads, "whole Q/K load slots");
  static_assert(kW * kRowsPerBlock == kBlockThreads * kLoads, "whole V load slots");
  static_assert(kW * 5 <= 256, "scales and decays per window");
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int segment = lane % kLanesPerRow;
  const int row_group = lane / kLanesPerRow;
  const int row_local = (tid >> 5) * kRowsPerWave + row_group;
  const int row = blockIdx.x * kRowsPerBlock + row_local;
  const int kh = h % k_heads;
  const int vec0 = segment * kVec;
  const int channels = 2 * k_heads * d + v_heads * d;

  // Two window slots: q and k rows, the block's v rows, the three scales
  // and two decays per token.
  __shared__ float4 s_qk[2][2][kW][d / 4];
  __shared__ float s_v[2][kW][kRowsPerBlock];
  __shared__ float s_misc[2][kW][5];
#if LIE_GDN_FULL_HEAD
  static_assert(kW == 4, "full-head fusion preserves four-token delivery");
  // Ping-pong slots are retired by the next window's existing barrier.
  __shared__ float s_raw[2][kW][d];
#endif

  float* state_row = state + (static_cast<std::size_t>(h) * d + row) * d;
  auto* state4 = reinterpret_cast<float4*>(state_row);
  float4 s[kVec];
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    s[i] = state4[vec0 + i];
  }

  const int qk_which = LIE_GDN_FULL_HEAD ? ((tid & 255) >> 7) : (tid >> 7);
  const int qk_tok = (tid >> 5) & 3;
  const int qk_vec = tid & 31;
  const int v_tok = tid / kRowsPerBlock;
  const int v_row = tid % kRowsPerBlock;
  const int m_tok = tid / 5;
  const int m_idx = tid % 5;
  const float* qk_src =
      conv_out + (qk_which == 0 ? kh : k_heads + kh) * d + (qk_vec * 4);
  const float* v_src =
      conv_out + 2 * k_heads * d + h * d + blockIdx.x * kRowsPerBlock + v_row;
  const float* m_src =
      m_idx < 3 ? scales + kh * 3 + m_idx : ab + h * 2 + (m_idx - 3);
  const std::size_t m_stride = m_idx < 3 ? k_heads * 3 : v_heads * 2;
  struct FourWindow { float4 qk; float v, m; };
  // Named fragments avoid addressable local arrays in the eight-token ring.
  struct EightWindow { float4 qk0, qk1; float v0, v1, m; };
  using Window = std::conditional_t<kW == 4, FourWindow, EightWindow>;
  Window r0;
  Window r1;
  Window r2;
  const auto load_window = [&](int w, Window& r) {
    const int last = static_cast<int>(n_tokens) - 1;
    if constexpr (kW == 4) {
      // Keep the qualified delivery expression/hoisting for the control.
      const int t_qk = min((w * kW) + qk_tok, last);
      const int t_v = min((w * kW) + v_tok, last);
      if (!LIE_GDN_FULL_HEAD || tid < 256)
        r.qk = *reinterpret_cast<const float4*>(
            qk_src + static_cast<std::size_t>(t_qk) * channels);
      r.v = v_src[static_cast<std::size_t>(t_v) * channels];
    } else {
#pragma unroll
      for (int j = 0; j < kLoads; ++j) {
        const int slot = tid + j * 256;
        const int which = slot / (kW * (d / 4));
        const int qt = (slot / (d / 4)) % kW;
        const int qv = slot % (d / 4);
        const int vt = slot / kRowsPerBlock;
        const int vr = slot % kRowsPerBlock;
        const int tq = min(w * kW + qt, last);
        const int tv = min(w * kW + vt, last);
        const float* qsrc = conv_out + (which == 0 ? kh : k_heads + kh) * d;
        const float4 qk = *reinterpret_cast<const float4*>(
            qsrc + static_cast<std::size_t>(tq) * channels + qv * 4);
        const float v = conv_out[static_cast<std::size_t>(tv) * channels +
            2 * k_heads * d + h * d + blockIdx.x * kRowsPerBlock + vr];
        if (j == 0) { r.qk0 = qk; r.v0 = v; }
        else { r.qk1 = qk; r.v1 = v; }
      }
    }
    if (tid < 5 * kW) {
      const int t_m = min((w * kW) + m_tok, last);
      r.m = m_src[static_cast<std::size_t>(t_m) * m_stride];
    }
  };
  const int qk_slot = ((qk_vec % kVec) * kLanesPerRow) + (qk_vec / kVec);
  const auto commit_window = [&](const Window& r, int lds) {
    if constexpr (kW == 4) {
      if (!LIE_GDN_FULL_HEAD || tid < 256)
        s_qk[lds][qk_which][qk_tok][qk_slot] = r.qk;
      s_v[lds][v_tok][v_row] = r.v;
    } else {
#pragma unroll
      for (int j = 0; j < kLoads; ++j) {
        const int slot = tid + j * 256;
        const int which = slot / (kW * (d / 4));
        const int qt = (slot / (d / 4)) % kW;
        const int qv = slot % (d / 4);
        const int qslot = (qv % kVec) * kLanesPerRow + qv / kVec;
        s_qk[lds][which][qt][qslot] = j == 0 ? r.qk0 : r.qk1;
        s_v[lds][slot / kRowsPerBlock][slot % kRowsPerBlock] = j == 0 ? r.v0 : r.v1;
      }
    }
    if (tid < 5 * kW) {
      s_misc[lds][m_tok][m_idx] = r.m;
    }
  };

  const int n_windows = (static_cast<int>(n_tokens) + kW - 1) / kW;
  load_window(0, r0);
  if (n_windows > 1) {
    load_window(1, r1);
  }
  if (n_windows > 2) {
    load_window(2, r2);
  }
  commit_window(r0, 0);
  __syncthreads();
#if !LIE_GDN_FULL_HEAD
  float* out_base = raw + h * d;
#endif
  // `cur` held window w (committed already) and takes window w + 3;
  // `next` holds window w + 1, committed after this window's tokens.
  const auto window = [&](int w, Window& cur, const Window& next) {
    if (w >= n_windows) {
      return;
    }
    const int lds = w & 1;
    if (w + kGdnWindowsAhead < n_windows) {
      load_window(w + kGdnWindowsAhead, cur);
    }
    const int t_end = min(kW, static_cast<int>(n_tokens) - (w * kW));
    for (int tl = 0; tl < t_end; ++tl) {
      const float4* q4 = s_qk[lds][0][tl];
      const float4* k4 = s_qk[lds][1][tl];
      const float decay = s_misc[lds][tl][3];
      float u = 0.0F;
      float p = 0.0F;
      float4 kc[kVec];
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const float4 qv = q4[(i * kLanesPerRow) + segment];
        kc[i] = k4[(i * kLanesPerRow) + segment];
        s[i].x *= decay;
        s[i].y *= decay;
        s[i].z *= decay;
        s[i].w *= decay;
        u += s[i].x * kc[i].x + s[i].y * kc[i].y + s[i].z * kc[i].z +
             s[i].w * kc[i].w;
        p += s[i].x * qv.x + s[i].y * qv.y + s[i].z * qv.z + s[i].w * qv.w;
      }
      GdnRowReduce(u, p);
      const float inv_k = s_misc[lds][tl][0];
      const float q_scale = s_misc[lds][tl][1];
      const float delta =
          (s_v[lds][tl][row_local] - u * inv_k) * s_misc[lds][tl][4];
      if (segment == 0) {
#if LIE_GDN_FULL_HEAD
        s_raw[lds][tl][row] =
            p * q_scale + delta * inv_k * q_scale * s_misc[lds][tl][2];
#else
        out_base[row] =
            p * q_scale + delta * inv_k * q_scale * s_misc[lds][tl][2];
#endif
      }
      const float update = delta * inv_k;
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        s[i].x += update * kc[i].x;
        s[i].y += update * kc[i].y;
        s[i].z += update * kc[i].z;
        s[i].w += update * kc[i].w;
      }
#if !LIE_GDN_FULL_HEAD
      out_base += v_heads * d;
#endif
    }
    // The other slot was last read one window ago (before the previous
    // barrier), so window w + 1 goes in without a second barrier.
    if (w + 1 < n_windows) {
      commit_window(next, lds ^ 1);
    }
    __syncthreads();
#if LIE_GDN_FULL_HEAD
    // Every wave has published this four-token raw tile. Four waves normalize
    // the four complete128-value rows; the other waves may start the next
    // recurrence window. Its barrier retires this LDS slot before reuse.
    if (tid < kW * 32) {
      const int token = w * kW + (tid >> 5);
      if (token < static_cast<int>(n_tokens)) {
        const std::size_t row = static_cast<std::size_t>(token) * v_heads + h;
        const float* src = s_raw[lds][tid >> 5];
        const float* zrow = z + static_cast<std::size_t>(token) * z_stride + h * d;
        void* out_q8 = nullptr;
        float* out = nullptr;
#include "gdn_epilogue_body.inc"
      }
    }
#endif
  };
  for (int w = 0; w < n_windows; w += kGdnWindowsAhead) {
    window(w, r0, r1);
    window(w + 1, r1, r2);
    window(w + 2, r2, r0);
  }
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    state4[vec0 + i] = s[i];
  }
