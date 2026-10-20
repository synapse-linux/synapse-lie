// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Derived from RoutedQ2HalfStorageKernel at the independent Gufo f783fedb
// integration and the retained LIE Q2 register-stage experiment. Included
// inside lie::qwen_hip::routed. Diagnostic only; no automatic model selection.
#ifndef LIE_QWEN_Q2_WAVE_HPP
#define LIE_QWEN_Q2_WAVE_HPP

struct Q2WaveOperand {
  std::uint32_t codes[8];
  std::uint32_t dm, scales;
};

__device__ __forceinline__ Q2WaveOperand Q2WaveFetch(
    const std::uint8_t* row, int group) {
  Q2WaveOperand f;
  const auto* block = row + (group / 8) * 84;
  __builtin_memcpy(f.codes, block + 16 + ((group % 8) / 4) * 32, 32);
  __builtin_memcpy(&f.dm, block + 80, 4);
  f.scales = block[2 * (group % 8)] |
             (std::uint32_t(block[2 * (group % 8) + 1]) << 8);
  const unsigned shift = 2 * unsigned(group % 4);
#pragma unroll
  for (int i = 0; i < 8; ++i)
    f.codes[i] = (f.codes[i] >> shift) & 0x03030303U;
  return f;
}

__device__ __forceinline__ void Q2WaveDecode(const Q2WaveOperand& f,
                                           std::uint32_t (&halves)[16]) {
  const __half2 dm = __builtin_bit_cast(__half2, f.dm);
#pragma unroll
  for (int part = 0; part < 2; ++part) {
    const unsigned sm = (f.scales >> (8 * part)) & 255U;
    float d = __low2float(dm) * float(sm & 15U);
    float bias = -__high2float(dm) * float(sm >> 4);
    // Same separately rounded FP32 coefficients and four FMA/F16 values
    // as the parent's LDS affine/palette path; no activation quantization.
    asm("" : "+v"(d), "+v"(bias));
    const uint2 palette = make_uint2(
        __builtin_bit_cast(std::uint32_t,
            __floats2half2_rn(fmaf(0.0F, d, bias), fmaf(1.0F, d, bias))),
        __builtin_bit_cast(std::uint32_t,
            __floats2half2_rn(fmaf(2.0F, d, bias), fmaf(3.0F, d, bias))));
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const unsigned code = f.codes[part * 4 + q];
      const unsigned lo =
          (__builtin_amdgcn_perm(code, code, 0x01010000U) << 1) | 0x01000100U;
      const unsigned hi =
          (__builtin_amdgcn_perm(code, code, 0x03030202U) << 1) | 0x01000100U;
      halves[part * 8 + 2 * q] =
          __builtin_amdgcn_perm(palette.y, palette.x, lo);
      halves[part * 8 + 2 * q + 1] =
          __builtin_amdgcn_perm(palette.y, palette.x, hi);
    }
  }
}

// Exactly M2560/K640, original physical K768, BN48, eight wave32 groups.
// Each wave owns sixteen output rows. Its half-waves load alternate K32
// groups, then exchange the exact reconstructed fragments. Activations are
// read directly and remain replicated as required by gfx11 WMMA. This trades
// block-wide LDS/barriers for potentially repeated global/cache reads.
__launch_bounds__(256) __global__ void RoutedQ2WaveStageKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    const std::int32_t* __restrict__ tiles,
    const std::int32_t* __restrict__ pad_bounds,
    const std::int32_t* __restrict__ rows_in,
    const std::int32_t* __restrict__ rows_out,
    const float*, float* __restrict__ out, __half*, std::size_t m,
    std::size_t k, const void* __restrict__ inverse_ptr) {
  constexpr int M = 2560, K = 640, BN = 48;
  if (m != M || k != K) return; // Uniform device guard; host must refuse first.
  const int tile = tiles[blockIdx.y];
  const int expert = tile & 0xffff;
  const int first = (tile >> 16) * BN;
  const int begin = pad_bounds[expert];
  const int count = pad_bounds[expert + 1] - begin;
  if (first >= count) return;
  const int live_tiles = std::min(3, (count - first + 15) / 16);
  const int lane = int(threadIdx.x) & 31;
  const int wave = int(threadIdx.x) >> 5;
  const int half = lane >> 4, sub = lane & 15;
  const int row = int(blockIdx.x) * 128 + wave * 16 + sub;
  const auto* weight = static_cast<const std::uint8_t*>(w) +
                      (std::size_t(expert) * M + row) * 252;
  const __half* input[3];
  int slots[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int token = first + j * 16 + sub;
    const int src = token < count ? rows_in[begin + token] : -1;
    slots[j] = token < count ? rows_out[begin + token] : -1;
    input[j] = src >= 0 ? x + std::size_t(src) * K : nullptr;
  }
  v8f acc[3] = {};
  Q2WaveOperand fetched = Q2WaveFetch(weight, half);
  for (int group = 0; group < K / 32; group += 2) {
    std::uint32_t own[16], peer[16];
    Q2WaveDecode(fetched, own);
    if (group + 2 < K / 32)
      fetched = Q2WaveFetch(weight, group + 2 + half);
#pragma unroll
    for (int q = 0; q < 16; ++q)
      peer[q] = __builtin_amdgcn_permlanex16(
          own[q], own[q], 0x76543210U, 0xfedcba98U, false, false);
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      std::uint32_t a_words[16];
#pragma unroll
      for (int q = 0; q < 16; ++q)
        a_words[q] = half == side ? own[q] : peer[q];
      v16h a_lo, a_hi;
      __builtin_memcpy(&a_lo, a_words, 32);
      __builtin_memcpy(&a_hi, a_words + 8, 32);
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        if (j >= live_tiles) continue; // Uniform across every wave.
        asm volatile("" ::: "memory");
        v16h b_lo = {}, b_hi = {};
        if (input[j]) {
          const __half* p = input[j] + (group + side) * 32;
          __builtin_memcpy(&b_lo, p, 32);
          __builtin_memcpy(&b_hi, p + 16, 32);
        }
        acc[j] = Wmma(a_lo, b_lo, acc[j]);
        acc[j] = Wmma(a_hi, b_hi, acc[j]);
      }
    }
  }
  auto* output = reinterpret_cast<__half*>(out);
  const auto* inverse = static_cast<const float*>(inverse_ptr);
  const int row0 = int(blockIdx.x) * 128 + wave * 16;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    std::uint32_t own[4] = {};
    if (slots[j] >= 0) {
      const float scale = inverse[slots[j]];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        float a = acc[j][2 * p] * scale, b = acc[j][2 * p + 1] * scale;
        asm("" : "+v"(a), "+v"(b));
        own[p] = __builtin_bit_cast(std::uint32_t,
            __halves2half2(__float2half_rn(a), __float2half_rn(b)));
      }
    }
    if (reinterpret_cast<std::uintptr_t>(output) % 16 == 0) {
      const unsigned send0 = half ? own[0] : own[2];
      const unsigned send1 = half ? own[1] : own[3];
      const unsigned peer0 = __builtin_amdgcn_permlanex16(
          send0, send0, 0x76543210U, 0xfedcba98U, false, false);
      const unsigned peer1 = __builtin_amdgcn_permlanex16(
          send1, send1, 0x76543210U, 0xfedcba98U, false, false);
      const unsigned e0 = half ? peer0 : own[0], o0 = half ? own[2] : peer0;
      const unsigned e1 = half ? peer1 : own[1], o1 = half ? own[3] : peer1;
      const uint4 packed = make_uint4((e0 & 0xffffU) | (o0 << 16),
          (e0 >> 16) | (o0 & 0xffff0000U), (e1 & 0xffffU) | (o1 << 16),
          (e1 >> 16) | (o1 & 0xffff0000U));
      if (slots[j] >= 0)
        *reinterpret_cast<uint4*>(output + std::size_t(slots[j]) * M +
                                 row0 + half * 8) = packed;
    } else if (slots[j] >= 0) {
      // Same per-value rounding with no alignment promise or shared scratch.
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const __half2 pair = __builtin_bit_cast(__half2, own[p]);
        __half* dst = output + std::size_t(slots[j]) * M + row0 + half + 4 * p;
        dst[0] = __low2half(pair);
        dst[2] = __high2half(pair);
      }
    }
  }
}
#endif
