// SPDX-License-Identifier: MIT
// Host-only bridge to the exact saved HIP handle; no numerical compilation.
#ifndef LIE_SSM_GROUP8_CPU_INTERCEPT
#include <hip/hip_runtime.h>
#endif
#include "lie/hip_qwen_ssm_group8_model.h"
extern "C" bool lie_hip_qwen_ssm_group8_resident(void) {
    hipFuncAttributes attributes{};
    // Clang's HIP kernel expression denotes the handle object's address.
    // Its stored value is the launch stub, a different runtime lookup key.
    if (!lie_ssm_group8_host_handle) return false;
    const void *kernel = static_cast<const void *>(&lie_ssm_group8_host_handle);
    return hipFuncGetAttributes(&attributes, kernel) == hipSuccess;
}
