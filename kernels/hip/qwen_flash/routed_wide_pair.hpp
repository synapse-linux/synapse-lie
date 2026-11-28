// SPDX-License-Identifier: MIT
// Copyright (c) 2026 gufo contributors.
// Port of RoutedPairF16Kernel from gufo-org/gufo 9fbe75107e9e1b6a662d4f3eae3d7510b247c3c5.
// Source: src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp.
// See third_party/gufo-LICENSE. LIE owns tile planning and dispatch.
#ifndef LIE_HIP_QWEN_ROUTED_WIDE_PAIR_HPP
#define LIE_HIP_QWEN_ROUTED_WIDE_PAIR_HPP

#include "routed_wide_down.hpp"

namespace lie::qwen_hip::routed {
// Paired Q4_K gate/up projection with SwiGLU over 64/128-token tiles (F16
// rows in and out). Each wave owns eight gate rows and their matching up
// rows as one 16-row WMMA tile, with the codes in registers; activations
// are the only LDS stage. A stage is one 32-byte nibble group: K32 blocks
// 2g (low nibbles) and 2g + 1 (high), whose 16-byte halves each hold one
// K16 fragment of both blocks.
//
// As in RoutedDownF16Kernel, each lane decodes the K16 fragment its WMMA
// reads first (lo in the lane the hardware reads, hi in its partner) and
// one v_permlanex16 per dword supplies the other. A superblock's codes and
// header are loaded raw one stage ahead and decoded when their stage is
// committed, so no stage waits on the loads it has just issued.
//
// Every output keeps the previous paired route's arithmetic: the same F16
// weights (code * (d * sc) - dmin * mn, rounded once to F16 pairs), the same
// chain of two K16 WMMAs per K32 block from zero in K order, and the same
// SwiGLU rounding, so a row matches the separate gate and up projections at
// every tile height.
//
// The dispatcher admits only M640/K2560. All ten feature tiles are full.
// grid (10, tiles): `tiles[y]` is expert | (BN-token tile << 16).
template<int BN>
__launch_bounds__(256) __global__
    void RoutedPairF16Kernel(const void* __restrict__ w_gate,
                             const void* __restrict__ w_up,
                             const __half* __restrict__ x,
                             const std::int32_t* __restrict__ tiles,
                             const std::int32_t* __restrict__ pad_bounds,
                             const std::int32_t* __restrict__ rows_in,
                             const std::int32_t* __restrict__ rows_out,
                             __half* __restrict__ out, std::size_t,
                             std::size_t) {
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[BN * 66 * sizeof(__half)];
  const std::int32_t tile = tiles[blockIdx.y];
  constexpr int TileStride = BN;
  constexpr bool DsWeights = false;
#include "routed_wide_pair_body.inc"
}

template<int BN, bool ShortTails = false, bool DsWeights = false>
__device__ __forceinline__ void RoutedPairMixedTile(const void* __restrict__ w_gate,
    const void* __restrict__ w_up, const __half* __restrict__ x,
    const std::int32_t* __restrict__ pad_bounds, const std::int32_t* __restrict__ rows_in,
    const std::int32_t* __restrict__ rows_out, __half* __restrict__ out,
    std::int32_t tile, std::uint8_t* lds) {
  constexpr int TileStride = BN == 32 && ShortTails ? 64 : BN;
#include "routed_wide_pair_body.inc"
}

__launch_bounds__(256) __global__ void RoutedPairMixedWidthKernel(const void* w_gate,
    const void* w_up, const __half* x, const std::int32_t* tiles, const std::int32_t* bounds,
    const std::int32_t* rows_in, const std::int32_t* rows_out, __half* out) {
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[128 * 66 * sizeof(__half)];
  const auto raw = static_cast<std::uint32_t>(tiles[blockIdx.y]);
  const auto tile = static_cast<std::int32_t>(raw & 0x7fffffffu);
  if (raw >> 31)
    RoutedPairMixedTile<128>(w_gate,w_up,x,bounds,rows_in,rows_out,out,tile,lds);
  else
    RoutedPairMixedTile<64>(w_gate,w_up,x,bounds,rows_in,rows_out,out,tile,lds);
}

__launch_bounds__(256) __global__ void RoutedPairDsHalfWaveKernel(const void* w_gate,
    const void* w_up, const __half* x, const std::int32_t* tiles, const std::int32_t* bounds,
    const std::int32_t* rows_in, const std::int32_t* rows_out, __half* out) {
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[128 * 66 * sizeof(__half)];
  const auto raw = static_cast<std::uint32_t>(tiles[blockIdx.y]);
  const auto tile = static_cast<std::int32_t>(raw & 0x7fffffffu);
  if (raw >> 31)
    RoutedPairMixedTile<128, false, true>(w_gate,w_up,x,bounds,rows_in,rows_out,out,tile,lds);
  else
    RoutedPairMixedTile<64, false, true>(w_gate,w_up,x,bounds,rows_in,rows_out,out,tile,lds);
}

// The short tile keeps the C17 route map's 64-row descriptor stride.
__launch_bounds__(256) __global__ void RoutedPairSmallTailMixedWidthKernel(
    const void* w_gate, const void* w_up, const __half* x, const std::int32_t* tiles,
    const std::int32_t* bounds, const std::int32_t* rows_in,
    const std::int32_t* rows_out, __half* out) {
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[128 * 66 * sizeof(__half)];
  const auto raw = static_cast<std::uint32_t>(tiles[blockIdx.y]);
  const auto tile = static_cast<std::int32_t>(raw & 0x7fffffffu);
  if (raw >> 31) {
    RoutedPairMixedTile<128, true>(w_gate,w_up,x,bounds,rows_in,rows_out,out,tile,lds);
  } else {
    const int expert = tile & 0xffff;
    const int remaining = bounds[expert + 1] - bounds[expert] - (tile >> 16) * 64;
    if (remaining <= 32)
      RoutedPairMixedTile<32, true>(w_gate,w_up,x,bounds,rows_in,rows_out,out,tile,lds);
    else
      RoutedPairMixedTile<64, true>(w_gate,w_up,x,bounds,rows_in,rows_out,out,tile,lds);
  }
}
}
#endif
