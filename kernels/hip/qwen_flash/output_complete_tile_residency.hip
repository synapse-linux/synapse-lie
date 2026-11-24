// SPDX-License-Identifier: MIT
// Host-only residency query; never emits another numerical GPU module.
#ifndef LIE_OUTPUT_COMPLETE_TILE_CPU_INTERCEPT
#include <hip/hip_runtime.h>
#endif
#include "lie/hip_qwen_output_complete_tile_model.h"

extern "C" bool lie_hip_qwen_output_complete_tile_resident(void) {
    hipFuncAttributes attributes{};
    const void *kernel = lie_qualify_output_fixed_kernel(2);
    return kernel && hipFuncGetAttributes(&attributes, kernel) == hipSuccess;
}
