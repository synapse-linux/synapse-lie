// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Preserved selected Gufo arithmetic at f783fedb; see third_party/gufo-NOTICE.
#ifndef LIE_QWEN_ROUTED_LAUNCH_REFERENCE_HPP
#define LIE_QWEN_ROUTED_LAUNCH_REFERENCE_HPP
#include "qwen_routed_recorder.hpp"
namespace lie::routed_reference {
#define hipLaunchKernelGGL(kernel,grid,block,shared,stream,...) ((void)stream,record(kernel,grid,block,__VA_ARGS__))
std::size_t RoutedCompactRows(std::size_t slots, std::size_t n_experts) {
  return slots + (n_experts * (kRoutedTileTokens - 1));
}
void RoutedCompact(const std::int32_t* ids, const std::uint32_t* counts,
                   std::int32_t* pad_bounds, std::int32_t* cursors,
                   std::int32_t* rows_token, std::int32_t* rows_slot,
                   std::uint32_t n_tokens, std::uint32_t k,
                   std::uint32_t n_experts, hipStream_t stream) {
  const std::size_t slots = static_cast<std::size_t>(n_tokens) * k;
  const std::size_t rows = RoutedCompactRows(slots, n_experts);
  (void)hipMemsetAsync(rows_token, 0xFF, rows * sizeof(std::int32_t), stream);
  (void)hipMemsetAsync(rows_slot, 0xFF, rows * sizeof(std::int32_t), stream);
  hipLaunchKernelGGL(RoutedPadBoundsKernel, dim3(1), dim3(1024), 0, stream,
                     counts, pad_bounds, cursors, n_experts);
  hipLaunchKernelGGL(RoutedScatterKernel, dim3(Blocks(slots)), dim3(kThreads),
                     0, stream, ids, pad_bounds, cursors, rows_token, rows_slot,
                     static_cast<std::uint32_t>(slots), k);
}
template<int BN, bool kPacked = false>
void LaunchRoutedIQ2(const void* gate, const void* up, const __half* x,
                     const std::int32_t* tiles, std::uint32_t n_tiles,
                     const std::int32_t* bounds, const std::int32_t* rows_token,
                     const std::int32_t* rows_slot, float* out, std::size_t m,
                     std::size_t k, hipStream_t stream) {
  const dim3 grid(static_cast<unsigned>((m + 63) / 64), n_tiles);
  if constexpr ((BN == 64 || BN == 128) && !kPacked) {
    if (m == 640 && k == 2560) {
      hipLaunchKernelGGL(
          (RoutedIq2FixedBoundsKernel<WeightType::kIQ2_XXS, 128, BN, 2, true, false>),
          grid, dim3(kThreads), 0, stream, gate, x, tiles, bounds, rows_token,
          rows_slot, nullptr, out, nullptr, m, k, up);
      return;
    }
  }
  hipLaunchKernelGGL(
      (RoutedF16GEMMKernel<WeightType::kIQ2_XXS, 128, BN, 2, true, kPacked>),
      grid, dim3(kThreads), 0, stream, gate, x, tiles, bounds, rows_token,
      rows_slot, nullptr, out, nullptr, m, k, up);
}

template<int BN, bool kPacked = false>
void LaunchRoutedQ2(const void* w, const float* x, const std::int32_t* tiles,
                    std::uint32_t n_tiles, const std::int32_t* pad_bounds,
                    const std::int32_t* rows_slot, float* out, std::size_t m,
                    std::size_t k, hipStream_t stream) {
  const dim3 grid(static_cast<unsigned>((m + 127) / 128), n_tiles);
  hipLaunchKernelGGL(
      (RoutedF16GEMMKernel<WeightType::kQ2_K, 128, BN, 2, false, kPacked>),
      grid, dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_slot,
      rows_slot, nullptr, out, nullptr, m, k, nullptr);
}

template<int BN>
bool LaunchRoutedF16(const void* w, WeightType type, const __half* x,
                     const std::int32_t* tiles, std::uint32_t n_tiles,
                     const std::int32_t* pad_bounds,
                     const std::int32_t* rows_in, const std::int32_t* rows_out,
                     const float* swiglu_gate, float* out, __half* out_half,
                     std::size_t m, std::size_t k, hipStream_t stream) {
  constexpr int kBM = 128;
  constexpr int kBK = 2;
  const dim3 grid(static_cast<unsigned int>((m + kBM - 1) / kBM), n_tiles);
  switch (type) {
    case WeightType::kQ4_K:
      if constexpr (BN > 48) {
        return false;
      } else {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<WeightType::kQ4_K, kBM, BN, kBK>), grid,
            dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
            rows_out, swiglu_gate, out, out_half, m, k, nullptr);
        return true;
      }
    case WeightType::kQ5_1:
      hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ5_1, kBM, BN, kBK>),
                         grid, dim3(kThreads), 0, stream, w, x, tiles,
                         pad_bounds, rows_in, rows_out, swiglu_gate, out,
                         out_half, m, k, nullptr);
      return true;
    case WeightType::kQ8_0:
      hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ8_0, kBM, BN, kBK>),
                         grid, dim3(kThreads), 0, stream, w, x, tiles,
                         pad_bounds, rows_in, rows_out, swiglu_gate, out,
                         out_half, m, k, nullptr);
      return true;
    case WeightType::kQ5_K:
      if constexpr (BN > 48) {
        return false;
      } else {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<WeightType::kQ5_K, kBM, BN, kBK>), grid,
            dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
            rows_out, swiglu_gate, out, out_half, m, k, nullptr);
        return true;
      }
    default:
      return false;
  }
}

template<int BN>
bool LaunchRoutedGatedF16(const void* gate, const void* up, WeightType type,
                          const __half* x, const std::int32_t* tiles,
                          std::uint32_t n_tiles, const std::int32_t* pad_bounds,
                          const std::int32_t* rows_in,
                          const std::int32_t* rows_out, __half* out,
                          std::size_t m, std::size_t k, hipStream_t stream) {
  if (m == 0 || k == 0 || k % 256 != 0 || n_tiles == 0 || out == nullptr) {
    return false;
  }
  const dim3 grid(static_cast<unsigned int>((m + 63) / 64), n_tiles);
  switch (type) {
    case WeightType::kQ4_K:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ4_K, 128, BN, 2, true>), grid,
          dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, up);
      return true;
    case WeightType::kQ5_K:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ5_K, 128, BN, 2, true>), grid,
          dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, up);
      return true;
    default:
      return false;
  }
}

template<int BN>
void LaunchRoutedQ2Scaled(const void* w, const __half* x, const float* inverse,
                          const std::int32_t* tiles, std::uint32_t n_tiles,
                          const std::int32_t* bounds, const std::int32_t* slots,
                          float* out, std::size_t m, std::size_t k,
                          hipStream_t stream) {
  hipLaunchKernelGGL(
      (RoutedF16GEMMKernel<WeightType::kQ2_K, 128, BN, 2, false, false, true>),
      dim3(static_cast<unsigned>((m + 127) / 128), n_tiles), dim3(256), 0,
      stream, w, x, tiles, bounds, slots, slots, nullptr, out, nullptr, m, k,
      inverse);
}

template<int BN>
void LaunchRoutedQ2HalfStorage(const void* w, const __half* x, const float* inverse,
                          const std::int32_t* tiles, std::uint32_t n_tiles,
                          const std::int32_t* bounds, const std::int32_t* slots,
                          __half* out, std::size_t m, std::size_t k,
                          hipStream_t stream) {
  hipLaunchKernelGGL(
      (RoutedQ2HalfStorageKernel<WeightType::kQ2_K, 128, BN, 2, false, false, true>),
      dim3(static_cast<unsigned>((m + 127) / 128), n_tiles), dim3(256), 0,
      stream, w, x, tiles, bounds, slots, slots, nullptr, reinterpret_cast<float*>(out), nullptr, m, k,
      inverse);
}
template<bool kPacked>
bool RoutedGatedIQ2GemmImpl(const void* gate, const void* up, const __half* x,
                            const std::int32_t* tiles, std::uint32_t n_tiles,
                            std::uint32_t tile_rows, const std::int32_t* bounds,
                            const std::int32_t* rows_token,
                            const std::int32_t* rows_slot, float* out,
                            std::size_t m, std::size_t k, hipStream_t stream) {
  if (!gate || !up || !x || !out || !tiles || !bounds || !rows_token ||
      !rows_slot || !m || !k || k % 256 || !n_tiles)
    return false;
  switch (tile_rows) {
    case 16:
      LaunchRoutedIQ2<16, kPacked>(gate, up, x, tiles, n_tiles, bounds,
                                   rows_token, rows_slot, out, m, k, stream);
      break;
    case 48:
      LaunchRoutedIQ2<48, kPacked>(gate, up, x, tiles, n_tiles, bounds,
                                   rows_token, rows_slot, out, m, k, stream);
      break;
    case 64:
      LaunchRoutedIQ2<64, kPacked>(gate, up, x, tiles, n_tiles, bounds,
                                   rows_token, rows_slot, out, m, k, stream);
      break;
    case 128:
      LaunchRoutedIQ2<128, kPacked>(gate, up, x, tiles, n_tiles, bounds,
                                    rows_token, rows_slot, out, m, k, stream);
      break;
    default:
      return false;
  }
  return true;
}
template<bool kPacked>
bool RoutedQ2GemmImpl(const void* w, const float* x, const std::int32_t* tiles,
                      std::uint32_t n_tiles, std::uint32_t tile_rows,
                      const std::int32_t* pad_bounds,
                      const std::int32_t* rows_slot, float* out, std::size_t m,
                      std::size_t k, hipStream_t stream) {
  if (w == nullptr || x == nullptr || out == nullptr || m == 0 || k != 640 ||
      n_tiles == 0)
    return false;
  switch (tile_rows) {
    case 16:
      LaunchRoutedQ2<16, kPacked>(w, x, tiles, n_tiles, pad_bounds, rows_slot,
                                  out, m, k, stream);
      break;
    case 48:
      LaunchRoutedQ2<48, kPacked>(w, x, tiles, n_tiles, pad_bounds, rows_slot,
                                  out, m, k, stream);
      break;
    case 64:
      LaunchRoutedQ2<64, kPacked>(w, x, tiles, n_tiles, pad_bounds, rows_slot,
                                  out, m, k, stream);
      break;
    default:
      return false;
  }
  return true;
}
bool RoutedGatedIQ2Gemm(const void* gate, const void* up, const __half* x,
                        const std::int32_t* tiles, std::uint32_t n_tiles,
                        std::uint32_t tile_rows, const std::int32_t* bounds,
                        const std::int32_t* rows_token,
                        const std::int32_t* rows_slot, float* out,
                        std::size_t m, std::size_t k, hipStream_t stream) {
  return RoutedGatedIQ2GemmImpl<false>(gate, up, x, tiles, n_tiles, tile_rows,
                                       bounds, rows_token, rows_slot, out, m, k,
                                       stream);
}
bool RoutedGatedIQ2GemmPacked(const void* gate, const void* up, const __half* x,
                              const std::int32_t* tiles, std::uint32_t n_tiles,
                              std::uint32_t tile_rows,
                              const std::int32_t* bounds,
                              const std::int32_t* rows_token,
                              const std::int32_t* rows_slot, std::uint32_t* out,
                              std::size_t m, std::size_t k,
                              hipStream_t stream) {
  return RoutedGatedIQ2GemmImpl<true>(
      gate, up, x, tiles, n_tiles, tile_rows, bounds, rows_token, rows_slot,
      reinterpret_cast<float*>(out), m, k, stream);
}
bool RoutedQ2Gemm(const void* w, const float* x, const std::int32_t* tiles,
                  std::uint32_t n_tiles, std::uint32_t tile_rows,
                  const std::int32_t* pad_bounds, const std::int32_t* rows_slot,
                  float* out, std::size_t m, std::size_t k,
                  hipStream_t stream) {
  return RoutedQ2GemmImpl<false>(w, x, tiles, n_tiles, tile_rows, pad_bounds,
                                 rows_slot, out, m, k, stream);
}
bool RoutedQ2GemmPacked(const void* w, const std::uint32_t* x,
                        const std::int32_t* tiles, std::uint32_t n_tiles,
                        std::uint32_t tile_rows, const std::int32_t* pad_bounds,
                        const std::int32_t* rows_slot, float* out,
                        std::size_t m, std::size_t k, hipStream_t stream) {
  return RoutedQ2GemmImpl<true>(w, reinterpret_cast<const float*>(x), tiles,
                                n_tiles, tile_rows, pad_bounds, rows_slot, out,
                                m, k, stream);
}
bool RoutedF16Gemm(const void* w, WeightType type, const __half* x,
                   const std::int32_t* tiles, std::uint32_t n_tiles,
                   std::uint32_t tile_rows, const std::int32_t* pad_bounds,
                   const std::int32_t* rows_in, const std::int32_t* rows_out,
                   const float* swiglu_gate, float* out, __half* out_half,
                   std::size_t m, std::size_t k, hipStream_t stream) {
  const std::size_t block_elems =
      (type == WeightType::kQ4_K || type == WeightType::kQ5_K) ? 256 : 64;
  if (m == 0 || k == 0 || k % block_elems != 0 || n_tiles == 0 ||
      (out_half == nullptr) == (out == nullptr)) {
    return false;
  }
  switch (tile_rows) {
    case 16:
      return LaunchRoutedF16<16>(w, type, x, tiles, n_tiles, pad_bounds,
                                 rows_in, rows_out, swiglu_gate, out, out_half,
                                 m, k, stream);
    case 48:
      return LaunchRoutedF16<48>(w, type, x, tiles, n_tiles, pad_bounds,
                                 rows_in, rows_out, swiglu_gate, out, out_half,
                                 m, k, stream);
    case 64:
      return LaunchRoutedF16<64>(w, type, x, tiles, n_tiles, pad_bounds,
                                 rows_in, rows_out, swiglu_gate, out, out_half,
                                 m, k, stream);
    default:
      return false;
  }
}
bool RoutedGatedF16Gemm(const void* gate, const void* up, WeightType type,
                        const __half* x, const std::int32_t* tiles,
                        std::uint32_t n_tiles, std::uint32_t tile_rows,
                        const std::int32_t* pad_bounds,
                        const std::int32_t* rows_in,
                        const std::int32_t* rows_out, __half* out,
                        std::size_t m, std::size_t k, hipStream_t stream) {
  if (tile_rows == 128) {
    return LaunchRoutedGatedF16<128>(gate, up, type, x, tiles, n_tiles,
                                     pad_bounds, rows_in, rows_out, out, m, k,
                                     stream);
  }
  return tile_rows == 64 &&
         LaunchRoutedGatedF16<64>(gate, up, type, x, tiles, n_tiles, pad_bounds,
                                  rows_in, rows_out, out, m, k, stream);
}
bool RoutedQ2ScaledGemm(const void* w, const __half* x, const float* inverse,
                        const std::int32_t* tiles, std::uint32_t n_tiles,
                        std::uint32_t tile_rows, const std::int32_t* bounds,
                        const std::int32_t* slots, float* out, std::size_t m,
                        std::size_t k, hipStream_t stream) {
  if (!w || !x || !inverse || !tiles || !bounds || !slots || !out || !m ||
      !n_tiles || k != 640)
    return false;
  switch (tile_rows) {
    case 16:
      LaunchRoutedQ2Scaled<16>(w, x, inverse, tiles, n_tiles, bounds, slots,
                               out, m, k, stream);
      break;
    case 48:
      LaunchRoutedQ2Scaled<48>(w, x, inverse, tiles, n_tiles, bounds, slots,
                               out, m, k, stream);
      break;
    case 64:
      LaunchRoutedQ2Scaled<64>(w, x, inverse, tiles, n_tiles, bounds, slots,
                               out, m, k, stream);
      break;
    default:
      return false;
  }
  return hipGetLastError() == hipSuccess;
}
bool RoutedQ2ScaledHalfGemm(const void* w, const __half* x, const float* inverse,
                        const std::int32_t* tiles, std::uint32_t n_tiles,
                        std::uint32_t tile_rows, const std::int32_t* bounds,
                        const std::int32_t* slots, __half* out, std::size_t m,
                        std::size_t k, hipStream_t stream) {
  if (!w || !x || !inverse || !tiles || !bounds || !slots || !out || !m ||
      !n_tiles || k != 640)
    return false;
  switch (tile_rows) {
    case 16:
      LaunchRoutedQ2HalfStorage<16>(w, x, inverse, tiles, n_tiles, bounds, slots,
                               out, m, k, stream);
      break;
    case 48:
      LaunchRoutedQ2HalfStorage<48>(w, x, inverse, tiles, n_tiles, bounds, slots,
                               out, m, k, stream);
      break;
    case 64:
      LaunchRoutedQ2HalfStorage<64>(w, x, inverse, tiles, n_tiles, bounds, slots,
                               out, m, k, stream);
      break;
    default:
      return false;
  }
  return hipGetLastError() == hipSuccess;
}
bool PackQ2ScaledRows(const float* x, __half* out, float* inverse,
                      std::uint32_t rows, std::size_t cols,
                      hipStream_t stream) {
  if (!x || !out || !inverse || !rows || cols != 640)
    return false;
  hipLaunchKernelGGL(PackQ2ScaledWaveRowsKernel, dim3((rows - 1) / 8 + 1),
                     dim3(256), 0, stream, x, out, inverse, rows);
  return hipGetLastError() == hipSuccess;
}
#undef hipLaunchKernelGGL
}
#endif
