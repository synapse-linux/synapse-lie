// SPDX-License-Identifier: MIT
// Host-only module binding: HIP requires the address of the generated host key.
#include <hip/hip_runtime.h>
extern "C" const void *lie_qwen_q8_cu_mode_host_key;
extern "C" int lie_hip_qwen_q8_cu_mode_resident(void) {
    hipFuncAttributes attributes{};
    const auto status=hipFuncGetAttributes(&attributes,
        static_cast<const void *>(&lie_qwen_q8_cu_mode_host_key));
    return status==hipSuccess&&attributes.maxThreadsPerBlock==64&&
        attributes.sharedSizeBytes==2560?0:-3;
}
