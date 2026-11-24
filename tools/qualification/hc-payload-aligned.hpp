// SPDX-License-Identifier: MIT
// Qualification allocation views only. Include after the original Owned class;
// its cleanup retains each raw allocation rather than freeing an interior view.
#ifndef LIE_QUALIFICATION_HC_PAYLOAD_ALIGNED_HPP
#define LIE_QUALIFICATION_HC_PAYLOAD_ALIGNED_HPP
#include "output-origin.h"
#include <cstddef>
#include <cstdint>

template<std::size_t Guard> struct HcPayloadAlignedOwned : Owned {
  template<class T> T *take(std::size_t count) {
    require(count && count <= (SIZE_MAX - 255) / sizeof(T) &&
            Guard <= SIZE_MAX / sizeof(T), "HC aligned allocation overflow");
    const std::size_t bytes = count * sizeof(T);
    auto *raw = Owned::take<std::uint8_t>(bytes + 255);
    lie_output_origin view{};
    require(lie_output_origin_plan(reinterpret_cast<std::uintptr_t>(raw),
            bytes, Guard * sizeof(T), &view), "HC aligned allocation view refused");
    return reinterpret_cast<T *>(view.start);
  }
};
#endif
