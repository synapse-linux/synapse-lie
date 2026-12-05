// SPDX-License-Identifier: MIT
#ifndef LIE_QWEN_VOCABULARY_PREVIEW_LAYOUT_HPP
#define LIE_QWEN_VOCABULARY_PREVIEW_LAYOUT_HPP
#include <stdint.h>
#if defined(__HIP__)
#define LIE_PREVIEW_HD __host__ __device__ __attribute__((always_inline))
#else
#define LIE_PREVIEW_HD
#endif

namespace lie::qwen_hip::vocabulary_preview {
struct Codes {
    uint32_t high4;
    uint8_t bit3;
};

LIE_PREVIEW_HD constexpr uint32_t spread(uint32_t bits) {
    return ((bits & 15u) * 0x00204081u & 0x01010101u) << 3;
}

LIE_PREVIEW_HD constexpr uint8_t gather3(uint32_t bytes) {
    return static_cast<uint8_t>(((bytes >> 3) & 1u) |
           ((bytes >> 10) & 2u) | ((bytes >> 17) & 4u) | ((bytes >> 24) & 8u));
}

LIE_PREVIEW_HD constexpr Codes pack(uint32_t first, uint32_t second) {
    return {((first >> 4) & 0x0f0f0f0fu) | (second & 0xf0f0f0f0u),
            static_cast<uint8_t>(gather3(first) | (gather3(second) << 4))};
}

LIE_PREVIEW_HD constexpr uint32_t first(uint32_t high4, uint8_t bit3) {
    return ((high4 << 4) & 0xf0f0f0f0u) | spread(bit3) | 0x04040404u;
}

LIE_PREVIEW_HD constexpr uint32_t second(uint32_t high4, uint8_t bit3) {
    return (high4 & 0xf0f0f0f0u) | spread(bit3 >> 4) | 0x04040404u;
}

LIE_PREVIEW_HD constexpr uint32_t first4(uint32_t high4) {
    return ((high4 << 4) & 0xf0f0f0f0u) | 0x08080808u;
}

LIE_PREVIEW_HD constexpr uint32_t second4(uint32_t high4) {
    return (high4 & 0xf0f0f0f0u) | 0x08080808u;
}

// Return four signed byte corrections. The fifth bit changes the
// midpoint of a signed 16-code bucket by -4 or +4 for each code.
LIE_PREVIEW_HD constexpr uint32_t correction4(uint8_t bit3_mask) {
    return 0xfcfcfcfcu ^ ((spread(bit3_mask) >> 3) * 0xf8u);
}
}

#undef LIE_PREVIEW_HD
#endif
