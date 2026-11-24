// SPDX-License-Identifier: MIT
// Host-only bridge; the numerical object remains the exact qualified input.
#include <hip/hip_runtime.h>
extern "C" const void *lie_q8_weight_cache_hint_host_key;
extern "C" int lie_hip_qwen_q8_weight_cache_hint_resident(void) {
    hipFuncAttributes attributes{};
    const auto status=hipFuncGetAttributes(&attributes,
        static_cast<const void *>(&lie_q8_weight_cache_hint_host_key));
    return status==hipSuccess&&attributes.maxThreadsPerBlock==64&&
        attributes.sharedSizeBytes==2560?0:-3;
}
