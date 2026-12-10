// SPDX-License-Identifier: MIT
#pragma once
#include <cuda_runtime.h>

namespace lie_hc_quarter {
// Exact power-of-two scale with explicit RN-even and gradual underflow.
// No fast-math or BF16 arithmetic: the existing BF16 conversion follows this.
// Device qualification must include every raw F32 input, especially NaNs and
// the normal/subnormal boundary; source equivalence alone is not admission.
__device__ __forceinline__ float scale(float value) {
    return __fmul_rn(value,0x1p-2f);
}
}
