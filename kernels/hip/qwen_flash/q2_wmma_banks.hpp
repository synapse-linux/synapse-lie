// SPDX-License-Identifier: MIT
// Diagnostic register-delivery hypothesis. Arithmetic remains in compiler WMMA
// intrinsics, so the backend retains dependency/hazard handling.
#ifndef LIE_QWEN_Q2_WMMA_BANKS_HPP
#define LIE_QWEN_Q2_WMMA_BANKS_HPP
#include "f16_math.hpp"
namespace lie::qwen_hip::q2_wmma_banks {
using f16_math::v16h;
using f16_math::v8f;

template<int Tile>
__device__ __forceinline__ v8f Pair(v16h& a0, v16h& a1,
                                   v16h b0, v16h b1, v8f c) {
  static_assert(Tile >= 0 && Tile < 3);
  // gfx1151-only experiment: source starts have residues 2, 0, 1 modulo 4.
  // An empty constrained asm is an allocation boundary, not a GPU instruction.
  // The weight fragments are allocation identities across token tiles. Pass
  // them by reference to avoid retaining a second copy across this boundary.
  // Both K16 operations and their ordered F32 accumulator are unchanged.
#define LIE_Q2_PIN_PAIR(C) \
  asm("" : "+{" C "}"(c), "+{v[26:33]}"(a0), "+{v[34:41]}"(a1), \
           "+{v[80:87]}"(b0), "+{v[88:95]}"(b1))
  if constexpr (Tile == 0) { LIE_Q2_PIN_PAIR("v[17:24]"); }
  if constexpr (Tile == 1) { LIE_Q2_PIN_PAIR("v[9:16]"); }
  if constexpr (Tile == 2) { LIE_Q2_PIN_PAIR("v[1:8]"); }
#undef LIE_Q2_PIN_PAIR
  c = f16_math::Wmma(a0, b0, c);
  return f16_math::Wmma(a1, b1, c);
}
}
#endif
