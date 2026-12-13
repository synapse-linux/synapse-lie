// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors, Synapse adaptations.
// Inline at both compact stores to preserve the qualified register layout.
if (j == 0 && h < k_heads) {
#pragma unroll
  for (std::uint32_t i = 0; i < slice; ++i)
    snap[h * d + i0 + i] = kr[i];
}
if (lane == 0) {
  if (j == 0) {
    snap[k_heads * d + h] = decay;
    snap[k_heads * d + v_heads + h] = b;
  }
  snap[k_heads * d + 2 * v_heads + h * d + j] = error;
}
