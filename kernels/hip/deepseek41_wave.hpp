// SPDX-License-Identifier: MIT
#ifndef LIE_DEEPSEEK41_WAVE_HPP
#define LIE_DEEPSEEK41_WAVE_HPP
#include <hip/hip_runtime.h>

namespace lie::deepseek41_hip {
__device__ inline float wave_sum(float value) {
    for (int step = 16; step > 0; step >>= 1)
        value += __shfl_down(value, step, 32);
    return value;
}
}
#endif
