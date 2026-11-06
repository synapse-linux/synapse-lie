// SPDX-License-Identifier: MIT
// Host-only preparation for the exact, separately qualified eight-argument leaf.
#include <hip/hip_runtime.h>
extern "C" const void *lie_qwen_q8_generic_cu_host_key;
extern "C" int lie_hip_qwen_q8_generic_cu_resident(void) {
    hipFuncAttributes attributes{};
    const auto status=hipFuncGetAttributes(&attributes,
        static_cast<const void *>(&lie_qwen_q8_generic_cu_host_key));
    return status==hipSuccess&&attributes.maxThreadsPerBlock==32&&
        attributes.sharedSizeBytes==0?0:-3;
}
