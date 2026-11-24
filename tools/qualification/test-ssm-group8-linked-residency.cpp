// SPDX-License-Identifier: MIT
// Intercept the real linked HIP bridge; the saved numerical object stays exact.
#include <hip/hip_runtime.h>
#include "lie/hip_qwen_ssm_group8_model.h"
#include <cassert>
#include <cstdio>
static unsigned calls;
static hipError_t status;
extern "C" hipError_t __wrap_hipFuncGetAttributes(hipFuncAttributes *attributes,
                                                const void *function) {
    assert(attributes && function == static_cast<const void *>(&lie_ssm_group8_host_handle));
    assert(function != lie_ssm_group8_host_handle);
    ++calls;
    return status;
}
int main() {
    assert(lie_ssm_group8_host_handle);
    status = hipSuccess;
    assert(lie_hip_qwen_ssm_group8_resident() && calls == 1);
    status = hipErrorInvalidDeviceFunction;
    assert(!lie_hip_qwen_ssm_group8_resident() && calls == 2);
    status = hipErrorInvalidValue;
    assert(!lie_hip_qwen_ssm_group8_resident() && calls == 3);
    std::puts("Actual linked SSM bridge: handle address, distinct stored stub, both errors preserved; CPU interception only");
}
