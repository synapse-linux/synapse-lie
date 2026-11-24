// SPDX-License-Identifier: MIT
// Host-only bridge to the exact saved HIP handle; no numerical compilation.
#ifndef LIE_SSM_GROUP8_CPU_INTERCEPT
#include <hip/hip_runtime.h>
#endif
#include "lie/hip_qwen_ssm_group8_model.h"
extern "C" bool lie_hip_qwen_ssm_group8_resident(void) {
    hipFuncAttributes attributes{};
    const void *kernel = lie_ssm_group8_host_handle;
    return kernel && hipFuncGetAttributes(&attributes, kernel) == hipSuccess;
}
