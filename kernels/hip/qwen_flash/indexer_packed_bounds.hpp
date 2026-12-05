// SPDX-License-Identifier: MIT
#ifndef LIE_INDEXER_PACKED_BOUNDS_HPP
#define LIE_INDEXER_PACKED_BOUNDS_HPP
#include <cstdint>

namespace packed_bounds {
#if defined(__HIP__)
#define LIE_PACKED_BOUNDS_INLINE __host__ __device__ constexpr
#else
#define LIE_PACKED_BOUNDS_INLINE constexpr
#endif

// The cutoff histogram already ranks positive F32 values by their high
// 17 bits. Retain all of those bits within a 128-exponent window.
inline constexpr unsigned shift = 14;
inline constexpr unsigned first_bin = 32768;
inline constexpr unsigned high_sentinel = 65535;
inline constexpr unsigned last_bin = first_bin + high_sentinel - 2;
inline constexpr std::uint32_t fraction_mask = (1u << shift) - 1;
inline constexpr std::uint32_t infinity = 0x7f800000u;

LIE_PACKED_BOUNDS_INLINE unsigned encode(std::uint32_t bits, bool upper) {
  const unsigned bin = (bits & 0x7fffffffu) >> shift;
  if (bin < first_bin) return 0;
  if (bin > last_bin) return high_sentinel - !upper;
  return bin - first_bin + 1;
}

LIE_PACKED_BOUNDS_INLINE std::uint32_t pack(std::uint32_t low, std::uint32_t high) {
  return encode(low, false) | (encode(high, true) << 16);
}

LIE_PACKED_BOUNDS_INLINE unsigned lower_bin(std::uint32_t interval) {
  const unsigned code = interval & 65535u;
  return code ? first_bin + code - 1 : 0;
}

LIE_PACKED_BOUNDS_INLINE std::uint32_t upper_bits(std::uint32_t interval) {
  const unsigned code = interval >> 16;
  if (code == high_sentinel) return infinity;
  const unsigned next_bin = first_bin + code;
  return (next_bin << shift) - 1;
}

#undef LIE_PACKED_BOUNDS_INLINE
} // namespace packed_bounds
#endif
