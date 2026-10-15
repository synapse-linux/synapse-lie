// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#ifndef LIE_HIP_QWEN_Q8_LAYOUT_HPP
#define LIE_HIP_QWEN_Q8_LAYOUT_HPP
#include "lie/qwen_stage.h"
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
namespace lie::qwen_hip::q8_layout {
constexpr std::size_t kQ8ActTileTokens = LIE_QWEN_Q8_TILE_TOKENS;
constexpr std::size_t kQ8ActTileBytes = LIE_QWEN_Q8_TILE_BYTES;
constexpr std::size_t kQ8ActScaleOffset = LIE_QWEN_Q8_SCALE_OFFSET;
__device__ __forceinline__ std::int8_t* Q8ActTile(void* base,
                                                  std::size_t num_blocks,
                                                  std::size_t tt,
                                                  std::size_t kb) {
  return static_cast<std::int8_t*>(base) +
         (((tt * num_blocks) + kb) * kQ8ActTileBytes);
}
}
#endif
