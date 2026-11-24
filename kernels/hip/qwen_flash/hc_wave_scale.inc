// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Shared wave-owned final fold; includer provides original normalization width.
#ifndef LIE_HC_NORM_WIDTH
#error "The original runtime normalization width is required"
#endif
    // Existing CTA barrier has published all eight wave partials. Four lanes
    // in each wave retain the original ascending q sum, one stream each.
    // Broadcast after reconvergence; every lane executes every shuffle.
    float owned_scale = 0.0F;
    if (lane < kStreams) {
      float total = 0.0F;
      for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
        total += shared[lane][q];
      }
      owned_scale = rsqrtf(total / static_cast<float>(LIE_HC_NORM_WIDTH) + eps);
    }
#pragma unroll
    for (std::uint32_t k = 0; k < kStreams; ++k) {
      scale[k] = __shfl(owned_scale, static_cast<int>(k), 32);
    }
