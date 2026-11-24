// SPDX-License-Identifier: MIT
// Host-only bridge to the compiler-generated key,not its stored pointer value.
#include <hip/hip_runtime.h>
extern "C" const void *lie_q8_cu_mode_host_key;
extern "C" int lie_q8_cu_mode_model_resident(void) {
    hipFuncAttributes attributes{};
    const auto status=hipFuncGetAttributes(&attributes,
        static_cast<const void *>(&lie_q8_cu_mode_host_key));
    if(status!=hipSuccess||attributes.maxThreadsPerBlock!=64||attributes.sharedSizeBytes!=2560)
        return -3;
    return 0;
}
