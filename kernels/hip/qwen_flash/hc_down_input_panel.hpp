// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>

template<unsigned Panel>
__host__ __device__ constexpr std::size_t HcInputPanelOffset(unsigned row, unsigned feature) {
  constexpr unsigned hidden = 10240, stage = 256;
  static_assert(Panel == 32 && hidden % stage == 0);
  return (static_cast<std::size_t>(row / Panel) * (hidden / stage) + feature / stage)
      * Panel * stage + (row % Panel) * stage + feature % stage;
}
