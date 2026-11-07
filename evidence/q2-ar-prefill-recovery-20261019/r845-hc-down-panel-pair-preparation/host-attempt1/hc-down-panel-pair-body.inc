// SPDX-License-Identifier: MIT
// Shared original HC-down arithmetic, adapted from ggml at the pin/license
// retained in hc_down_f16.hip. Only the diagnostic output epilogue is optional.
  constexpr int WAVES_M = BM / WTM, WAVES_N = (256 / 32) / WAVES_M,
                TM = WTM / 16, TN = WTN / 16;
  static_assert(WAVES_M * WTM == BM && WAVES_N * WTN == BN &&
                    WAVES_M * WAVES_N == 256 / 32,
                "8 waves cover the tile");
  constexpr int LDS = BK + 8, CPR = BK / 8;  // 16-byte chunks per row slice
  constexpr int A_IT = (BM * CPR + 256 - 1) / 256,
                B_IT = (BN * CPR + 256 - 1) / 256;
  __shared__ __align__(16) std::uint16_t As[NBUF][BM * LDS];
  __shared__ __align__(16) std::uint16_t Bs[NBUF][BN * LDS];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int wm = wave % WAVES_M, wn = wave / WAVES_M;
  const int m0 = blockIdx.x * (2 * BM), t0 = blockIdx.y * BN;
  const bool paired = m0 + BM < M;
  // global and LDS element offsets of this thread's chunks; rows past the
  // matrix are clamped to its last row (they only feed outputs that are never
  // stored), chunks past the tile (BM * CPR not a multiple of the block) are
  // not stored
  const std::uint16_t* ap[A_IT];
  const std::uint16_t* bp[B_IT];
  int al[A_IT], bl[B_IT];
#pragma unroll
  for (int i = 0; i < A_IT; ++i) {
    const int c = tid + i * 256;
    ap[i] = W + (size_t)min(m0 + c / CPR, M - 1) * ldw + (c % CPR) * 8;
    al[i] = c < BM * CPR ? (c / CPR) * LDS + (c % CPR) * 8 : -1;
  }
#pragma unroll
  for (int i = 0; i < B_IT; ++i) {
    const int c = tid + i * 256;
    bp[i] = X + (size_t)min(t0 + c / CPR, T - 1) * ldx + (c % CPR) * 8;
    bl[i] = c < BN * CPR ? (c / CPR) * LDS + (c % CPR) * 8 : -1;
  }
  HcDownVector4 ra[A_IT], rb[B_IT], paired_ra[A_IT];
#pragma unroll
  for (int i = 0; i < A_IT; ++i)
    ra[i] = *(const HcDownVector4*)ap[i];
#pragma unroll
  for (int i = 0; i < B_IT; ++i)
    rb[i] = *(const HcDownVector4*)bp[i];
#pragma unroll
  for (int i = 0; i < A_IT; ++i)
    if (al[i] >= 0)
      *(HcDownVector4*)(As[0] + al[i]) = ra[i];
#pragma unroll
  for (int i = 0; i < B_IT; ++i)
    if (bl[i] >= 0)
      *(HcDownVector4*)(Bs[0] + bl[i]) = rb[i];
  __syncthreads();
  v8f acc[2][TM][TN], high[2][TM][TN]{};
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e)
        acc[0][i][j][e] = acc[1][i][j][e] = 0.f;
  const int nks = K / BK, r = lane & 15;
  for (int ks = 0; ks < nks; ++ks) {
    const int s = NBUF == 2 ? (ks & 1) : 0;
    const bool more = ks + 1 < nks;
    if (more) {  // next K step's global loads in flight during this step's
                 // WMMAs
      const int k0 = (ks + 1) * BK;
#pragma unroll
      for (int i = 0; i < A_IT; ++i)
        ra[i] = *(const HcDownVector4*)(ap[i] + k0);
#pragma unroll
      for (int i = 0; i < B_IT; ++i)
        rb[i] = *(const HcDownVector4*)(bp[i] + k0);
    }
    // The second panel loads only for groups 0 and 1. Group 2 has
    // exactly one valid 64-feature panel; no row-320 address is read.
    if (paired) {
#pragma unroll
      for (int i = 0; i < A_IT; ++i)
        paired_ra[i] = *(const HcDownVector4*)(ap[i] + BM * ldw + ks * BK);
    }
#pragma unroll 2
    for (int kk = 0; kk < BK; kk += 16) {
      v16h a[TM], b[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i)
        a[i] = HcDownFragment16(As[s] + (wm * WTM + i * 16 + r) * LDS + kk);
#pragma unroll
      for (int j = 0; j < TN; ++j)
        b[j] = HcDownFragment16(Bs[s] + (wn * WTN + j * 16 + r) * LDS + kk);
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          // Preserve two FP32 K16 chains, alternating within each K32 pair.
          if ((kk & 16) == 0)
            acc[0][i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b[j], a[i],
                                                                   acc[0][i][j]);
          else
            high[0][i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b[j], a[i],
                                                                    high[0][i][j]);
        }
    }
    if (paired) {
      // All waves retire panel-0 A reads before replacing As. Bs is
      // retained unchanged until both panels have consumed this K tile.
      __syncthreads();
#pragma unroll
      for (int i = 0; i < A_IT; ++i)
        if (al[i] >= 0)
          *(HcDownVector4*)(As[s] + al[i]) = paired_ra[i];
      __syncthreads();
#pragma unroll 2
    for (int kk = 0; kk < BK; kk += 16) {
      v16h a[TM], b[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i)
        a[i] = HcDownFragment16(As[s] + (wm * WTM + i * 16 + r) * LDS + kk);
#pragma unroll
      for (int j = 0; j < TN; ++j)
        b[j] = HcDownFragment16(Bs[s] + (wn * WTN + j * 16 + r) * LDS + kk);
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          // Preserve two FP32 K16 chains, alternating within each K32 pair.
          if ((kk & 16) == 0)
            acc[1][i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b[j], a[i],
                                                                   acc[1][i][j]);
          else
            high[1][i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b[j], a[i],
                                                                    high[1][i][j]);
        }
    }
    }
#if defined(LIE_HC_DOWN_RETIRE_FINAL) && LIE_HC_DOWN_RETIRE_FINAL
    // All LDS operands have already been consumed into WMMA registers.
    // Only a following producer reuses this shared stage. The final epilogue
    // reads acc/high and writes independent output elements, never LDS.
    static_assert(NBUF == 1, "Final-stage retirement is qualified for one buffer");
    if (!more) break;
#endif
    if constexpr (NBUF == 1)
      __syncthreads();
    if (more) {  // NBUF 2: the other buffer was last read before the previous
                 // barrier
      const int sn = NBUF == 2 ? (s ^ 1) : 0;
#pragma unroll
      for (int i = 0; i < A_IT; ++i)
        if (al[i] >= 0)
          *(HcDownVector4*)(As[sn] + al[i]) = ra[i];
#pragma unroll
      for (int i = 0; i < B_IT; ++i)
        if (bl[i] >= 0)
          *(HcDownVector4*)(Bs[sn] + bl[i]) = rb[i];
    }
    __syncthreads();
  }
  {
  // lane holds output column m_base + (lane & 15) for token rows 2e + (lane >>
  // 4) of each 16-token fragment
  const int cm = lane & 15, cn = lane >> 4;
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int m = m0 + wm * WTM + i * 16 + cm;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int t = t0 + wn * WTN + j * 16 + 2 * e + cn;
        if (t < T && m < M) {
#if LIE_HC_DOWN_SILU_HALF
          float value = acc[0][i][j][e] + high[0][i][j][e];
          // The parent's raw global store rounds this addition before the
          // separately compiled SiLU sees it. Retain that boundary in a VGPR.
          asm volatile("" : "+v"(value));
          value = scalar::SiluF(value * scale);
          // Preserve the parent's F32 SiLU publication before narrowing.
          // Otherwise fast-math forms a mixed F16 FMA directly from the
          // numerator/reciprocal and bypasses this F32 rounding boundary.
          asm volatile("" : "+v"(value));
#if !defined(LIE_HC_DOWN_HALF_ONLY) || !LIE_HC_DOWN_HALF_ONLY
          D[(size_t)t * M + m] = value;
#endif
          H[(size_t)t * M + m] = __float2half_rn(value);
#else
          D[(size_t)t * M + m] = acc[0][i][j][e] + high[0][i][j][e];
#endif
        }
      }
    }
  }
  }
  if (paired) {
  // lane holds output column m_base + (lane & 15) for token rows 2e + (lane >>
  // 4) of each 16-token fragment
  const int cm = lane & 15, cn = lane >> 4;
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int m = m0 + BM + wm * WTM + i * 16 + cm;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int t = t0 + wn * WTN + j * 16 + 2 * e + cn;
        if (t < T && m < M) {
#if LIE_HC_DOWN_SILU_HALF
          float value = acc[1][i][j][e] + high[1][i][j][e];
          // The parent's raw global store rounds this addition before the
          // separately compiled SiLU sees it. Retain that boundary in a VGPR.
          asm volatile("" : "+v"(value));
          value = scalar::SiluF(value * scale);
          // Preserve the parent's F32 SiLU publication before narrowing.
          // Otherwise fast-math forms a mixed F16 FMA directly from the
          // numerator/reciprocal and bypasses this F32 rounding boundary.
          asm volatile("" : "+v"(value));
#if !defined(LIE_HC_DOWN_HALF_ONLY) || !LIE_HC_DOWN_HALF_ONLY
          D[(size_t)t * M + m] = value;
#endif
          H[(size_t)t * M + m] = __float2half_rn(value);
#else
          D[(size_t)t * M + m] = acc[1][i][j][e] + high[1][i][j][e];
#endif
        }
      }
    }
  }
  }
