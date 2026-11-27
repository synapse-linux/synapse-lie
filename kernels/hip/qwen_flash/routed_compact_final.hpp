// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#ifndef LIE_HIP_QWEN_ROUTED_COMPACT_FINAL_HPP
#define LIE_HIP_QWEN_ROUTED_COMPACT_FINAL_HPP

#include <hip/hip_runtime.h>
#include <cstdint>

namespace lie::qwen_hip::routed {
__global__ void BuildLastQ4Route(
    const std::int32_t* __restrict__ ids,
    std::int32_t* __restrict__ tiles,
    std::int32_t* __restrict__ bounds,
    std::int32_t* __restrict__ rows_in,
    std::int32_t* __restrict__ rows_out) {
    constexpr unsigned used = 10, experts = 512, token = 2047, block_rows = 16;
    // Each valid expert owns one padded 16-row bucket per selected slot.
    // Duplicate IDs share the first tile and keep their original output slots.
    constexpr int idle_tile = 3 << 16;  // 192 rows, beyond the full 160-row loan.
    const unsigned lane = threadIdx.x;
    __shared__ int selected[used];
    if (lane < used)
        selected[lane] = ids[lane];
    if (lane < used * block_rows) {
        rows_in[lane] = -1;
        rows_out[lane] = -1;
    }
    __syncthreads();
    for (unsigned e = lane; e <= experts; e += blockDim.x) {
        unsigned before = 0;
#pragma unroll
        for (unsigned i = 0; i < used; ++i)
            before += static_cast<unsigned>(selected[i]) < e;
        bounds[e] = before * block_rows;
    }
    if (lane >= used)
        return;
    const unsigned expert = static_cast<unsigned>(selected[lane]);
    if (expert >= experts) {
        tiles[lane] = idle_tile;
        return;
    }
    unsigned before = 0, prior_ties = 0;
#pragma unroll
    for (unsigned i = 0; i < used; ++i) {
        before += static_cast<unsigned>(selected[i]) < expert;
        prior_ties += i < lane && selected[i] == selected[lane];
    }
    const unsigned dst = before * block_rows + prior_ties;
    rows_in[dst] = token;
    rows_out[dst] = token * used + lane;
    tiles[lane] = expert | (prior_ties ? idle_tile : 0);
}

// Reuse each original 64/128-row tile that contains a retained routed slot.
__global__ void SelectLastQ4RouteTiles(
    const std::int32_t* __restrict__ descriptors,
    const std::int32_t* __restrict__ bounds,
    const std::int32_t* __restrict__ compact_slot,
    std::uint32_t* __restrict__ result) {
  constexpr unsigned first = 2047 * 10, end = first + 10;
  const auto raw = static_cast<std::uint32_t>(descriptors[blockIdx.x]);
  const unsigned tile = raw & 0x7fffffffU;
  const unsigned expert = tile & 0xffffU;
  const unsigned width = raw >> 31 ? 128 : 64;
  const int offset = static_cast<int>((tile >> 16) * width + threadIdx.x);
  const int base = bounds[expert];
  if (threadIdx.x >= width || offset >= bounds[expert + 1] - base)
    return;
  const unsigned slot = static_cast<unsigned>(compact_slot[base + offset]);
  if (slot >= first && slot < end)
    result[slot - first] = raw;
}
}

#endif
