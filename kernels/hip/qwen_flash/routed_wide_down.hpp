// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors.
// Port from gufo-org/gufo c887222caf6c2e1eeeae8363d763d13dc4852399.
// Source: src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp.
// See third_party/gufo-LICENSE. The surrounding launch contract belongs to LIE.
#ifndef LIE_HIP_QWEN_ROUTED_WIDE_DOWN_HPP
#define LIE_HIP_QWEN_ROUTED_WIDE_DOWN_HPP
#include "routed.hpp"
#include "lie/qwen_moe_vector.h"
#include "lie/qwen_ssm_q8_address.h"
#include "../packed_dot.hpp"
#include "../quantized_codebooks.hpp"
#include "../quantized_support.hpp"
#include <algorithm>
#include <type_traits>

namespace lie::qwen_hip::routed {
/// Lane i receives lane i ^ 16's value (XorLane(v, 16)) without tying the
/// result to v: every lane is active, so the instruction's old operand is
/// never read and needs no copy of v.
__device__ __forceinline__ std::uint32_t SwapHalves(std::uint32_t v) {
  std::uint32_t old;
  asm("" : "=v"(old));
  return static_cast<std::uint32_t>(
      __builtin_amdgcn_permlanex16(static_cast<int>(old), static_cast<int>(v),
                                   0x76543210, 0xfedcba98, false, false));
}

// Wide routed down projection (Q5_1 / Q8_0 weights, F16 rows in
// and out) over 128-token tiles: RoutedF16GEMMKernel's arithmetic, laid out
// like the paired gate/up waves. Each wave owns sixteen rows and keeps their
// codes in registers; activations are the only LDS stage.
//
// A gfx1151 WMMA reads the A operand of row r from one lane only: lane r for
// even rows, lane r + 16 for odd ones (the other copy is ignored). So each
// lane decodes one K16 half of its row's K32 block, the half the WMMA
// reading it needs first (lo in a reading lane, hi in its partner), and one
// v_permlanex16 per dword hands every reading lane its other half. Every
// weight is decoded once per wave instead of twice, with no selects.
//
// Every output keeps RoutedF16GEMMKernel's values exactly: the same F16
// weights (code + magic, then one packed FMA with the same scale and bias),
// the same F16 activations, the same chain of two K16 WMMAs per K32 block in
// K order from zero, and one round-to-nearest F16 store. Rows therefore do
// not depend on the tile height or on the other rows in the pass.
//
// grid (ceil(m / 128), tiles): `tiles[y]` is expert | (128-token tile << 16).
// MXFP4 keeps its E8M0 scale outside the half operand. A K32 partial uses
// the exact signed E2M1 codes, then contributes to the F32 accumulator with
// the per-row scale. The F32 output reuses the original vector epilogue.
// MXFP4 may put tokens on WMMA rows and output features on columns.
// In that layout each lane applies its own E8M0 scale to all eight
// outputs; the same F32 values return to the token-major epilogue.
// The K-stage producers exchange only LDS. The next global reads are
// lane-private and wait on their register uses. Output retirement still
// uses the original full workgroup barriers.
static __device__ __forceinline__ void RoutedLdsStageBarrier() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}

template<WeightType kType, int BN = 128, bool kMxRowScale = false>
__launch_bounds__(256) __global__
    void RoutedDownF16Kernel(const void* __restrict__ w,
                             const __half* __restrict__ x,
                             const std::int32_t* __restrict__ tiles,
                             const std::int32_t* __restrict__ pad_bounds,
                             const std::int32_t* __restrict__ rows_in,
                             const std::int32_t* __restrict__ rows_out,
                             std::conditional_t<kType == WeightType::kMXFP4, float, __half>*
                                 __restrict__ out, std::size_t requested_m,
                             std::size_t requested_k) {
  constexpr bool kLdsOnlyStageBarrier = false, kMxPersistentZero = false;
  constexpr bool kMxPaddingRow = false;
  constexpr int kFeatureTile = 128, kWorkgroupThreads = 256;
  constexpr int kMxfp4EpilogueTokens = 32;
  constexpr bool kPlane128 = false, kTypedPlane = false;
#include "routed_wide_down_body.inc"
}

template<WeightType kType, int BN, bool kMxRowScale, int kMxfp4EpilogueTokens = 32>
__launch_bounds__(256) __global__
    void RoutedDownWmmaZeroKernel(const void* __restrict__ w,
                                 const __half* __restrict__ x,
                                 const std::int32_t* __restrict__ tiles,
                                 const std::int32_t* __restrict__ pad_bounds,
                                 const std::int32_t* __restrict__ rows_in,
                                 const std::int32_t* __restrict__ rows_out,
                                 std::conditional_t<kType == WeightType::kMXFP4, float, __half>*
                                     __restrict__ out,
                                 std::size_t requested_m, std::size_t requested_k) {
  static_assert(kType == WeightType::kMXFP4 && kMxRowScale);
  constexpr bool kLdsOnlyStageBarrier = false, kMxPersistentZero = true;
  constexpr bool kMxPaddingRow = false;
  constexpr int kFeatureTile = 128, kWorkgroupThreads = 256;
  static_assert(kMxfp4EpilogueTokens == 32 || (BN == 128 && kMxfp4EpilogueTokens == 16));
  constexpr bool kPlane128 = false, kTypedPlane = false;
#include "routed_wide_down_body.inc"
}

template<WeightType kType, int BN, bool kMxRowScale, int kMxfp4EpilogueTokens = 32>
__launch_bounds__(256) __global__
    void RoutedDownPadAliasKernel(const void* __restrict__ w,
                                 const __half* __restrict__ x,
                                 const std::int32_t* __restrict__ tiles,
                                 const std::int32_t* __restrict__ pad_bounds,
                                 const std::int32_t* __restrict__ rows_in,
                                 const std::int32_t* __restrict__ rows_out,
                                 std::conditional_t<kType == WeightType::kMXFP4, float, __half>*
                                     __restrict__ out,
                                 std::size_t requested_m, std::size_t requested_k) {
  static_assert(kType == WeightType::kMXFP4 && kMxRowScale && kMxfp4EpilogueTokens == 32);
  constexpr bool kLdsOnlyStageBarrier = false, kMxPersistentZero = true;
  constexpr bool kMxPaddingRow = true;
  constexpr int kFeatureTile = 128, kWorkgroupThreads = 256;
  constexpr bool kPlane128 = false, kTypedPlane = false;
#include "routed_wide_down_body.inc"
}

template<WeightType kType, int BN = 128, bool kMxRowScale = false>
__launch_bounds__(256) __global__
    void RoutedDownLdsOnlyKernel(const void* __restrict__ w,
                             const __half* __restrict__ x,
                             const std::int32_t* __restrict__ tiles,
                             const std::int32_t* __restrict__ pad_bounds,
                             const std::int32_t* __restrict__ rows_in,
                             const std::int32_t* __restrict__ rows_out,
                             std::conditional_t<kType == WeightType::kMXFP4, float, __half>*
                                 __restrict__ out, std::size_t requested_m,
                             std::size_t requested_k) {
  static_assert(kType == WeightType::kMXFP4 && kMxRowScale);
  constexpr bool kLdsOnlyStageBarrier = true, kMxPersistentZero = false;
  constexpr bool kMxPaddingRow = false;
  constexpr int kFeatureTile = 128, kWorkgroupThreads = 256;
  constexpr int kMxfp4EpilogueTokens = 32;
  constexpr bool kPlane128 = false, kTypedPlane = false;
#include "routed_wide_down_body.inc"
}

static __global__ void Mxfp4Plane128Pack(const std::uint8_t* __restrict__ raw,
                                         std::uint8_t* __restrict__ packed) {
  constexpr unsigned plane = LIE_QWEN_MXFP4_PLANE_ROWS;
  constexpr unsigned stages = LIE_QWEN_MXFP4_DOWN_K / 64;
  const unsigned task = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned within_plane = task % plane;
  const unsigned panel = task / plane;
  const unsigned stage = panel % stages;
  const unsigned row = (panel / stages) * plane + within_plane;
  const auto* source = raw + (row * stages + stage) * 34;
  auto* target = packed + panel * (plane * 34);
  auto* codes = target + within_plane * 16;
  __builtin_memcpy(__builtin_assume_aligned(codes, 16), source + 1, 16);
  __builtin_memcpy(__builtin_assume_aligned(codes + plane * 16, 16), source + 18, 16);
  const std::uint16_t scales = source[0] | (static_cast<std::uint16_t>(source[17]) << 8);
  __builtin_memcpy(__builtin_assume_aligned(target + plane * 32 + within_plane * 2, 2),
                   &scales, sizeof(scales));
}

template<int BN, bool kMxPaddingRow, bool kTypedPlane = false>
__launch_bounds__(256) __global__ void RoutedDownPlane128Kernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    const std::int32_t* __restrict__ tiles, const std::int32_t* __restrict__ pad_bounds,
    const std::int32_t* __restrict__ rows_in, const std::int32_t* __restrict__ rows_out,
    float* __restrict__ out, std::size_t requested_m, std::size_t requested_k) {
  static_assert(BN == 64 || BN == 128);
  static_assert(!kTypedPlane || (BN == 128 && kMxPaddingRow));
  constexpr WeightType kType = WeightType::kMXFP4;
  constexpr bool kMxRowScale = true, kLdsOnlyStageBarrier = false, kMxPersistentZero = true;
  constexpr bool kPlane128 = true;
  constexpr int kFeatureTile = 128, kWorkgroupThreads = 256;
  constexpr int kMxfp4EpilogueTokens = 32;
#include "routed_wide_down_body.inc"
}

// Reuse each BN64 activation tile across sixteen waves at M2560/K640.
__launch_bounds__(512) static __global__ void RoutedDownMxfp4Bn64Bm256(
    const void* __restrict__ w, const __half* __restrict__ x,
    const std::int32_t* __restrict__ tiles, const std::int32_t* __restrict__ pad_bounds,
    const std::int32_t* __restrict__ rows_in, const std::int32_t* __restrict__ rows_out,
    float* __restrict__ out) {
  constexpr WeightType kType = WeightType::kMXFP4;
  constexpr int BN = 64;
  constexpr bool kMxRowScale = true, kLdsOnlyStageBarrier = false, kMxPersistentZero = false;
  constexpr bool kMxPaddingRow = false;
  constexpr std::size_t requested_m = 2560, requested_k = 640;
  constexpr int kFeatureTile = 256, kWorkgroupThreads = 512;
  constexpr int kMxfp4EpilogueTokens = 16;
  static_assert(requested_m % kFeatureTile == 0);
  constexpr bool kPlane128 = false, kTypedPlane = false;
#include "routed_wide_down_body.inc"
}
}
#endif
