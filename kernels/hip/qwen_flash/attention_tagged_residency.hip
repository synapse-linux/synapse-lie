// SPDX-License-Identifier: MIT
// Host-only bridge to retained early/late HIP handle objects. No device body.
#ifndef LIE_ATTN_TAGGED_CPU_INTERCEPT
#include <hip/hip_runtime.h>
#endif
#include "lie/hip_qwen_attention_tagged_model.h"
extern "C" bool lie_hip_qwen_attention_tagged_resident(bool late) {
    hipFuncAttributes attributes{};
    const void *const *handle=late?&lie_attn_qk_tagged_late_handle:&lie_attn_qk_tagged_early_handle;
    if(!*handle)return false;
    return hipFuncGetAttributes(&attributes,static_cast<const void*>(handle))==hipSuccess;
}
