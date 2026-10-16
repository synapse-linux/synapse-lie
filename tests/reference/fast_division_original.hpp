// SPDX-License-Identifier: MIT
// Original pinned Gufo/ggml host metadata only. No HIP or model execution.
#include <cstdint>
#include <limits>
#include <stdexcept>
namespace lie::fast_division_reference {
struct uint3 {uint32_t x,y,z;};
static uint3 make_uint3(uint32_t x,uint32_t y,uint32_t z){return {x,y,z};}
#pragma push_macro("GGML_ASSERT")
#undef GGML_ASSERT
#define GGML_ASSERT(value) do {if(!(value))throw std::runtime_error("original metadata refusal");}while(0)
static const uint3 init_fastdiv_values(uint64_t d_64) {
    GGML_ASSERT(d_64 != 0);
    GGML_ASSERT(d_64 <= std::numeric_limits<uint32_t>::max());

    uint32_t d = (uint32_t)d_64;

    // compute L = ceil(log2(d));
    uint32_t L = 0;
    while (L < 32 && (uint32_t{ 1 } << L) < d) {
        L++;
    }

    uint32_t mp = (uint32_t) ((uint64_t{ 1 } << 32) * ((uint64_t{ 1 } << L) - d) / d + 1);
    // pack divisor as well to reduce error surface
    return make_uint3(mp, L, d);
}
#pragma pop_macro("GGML_ASSERT")
}
