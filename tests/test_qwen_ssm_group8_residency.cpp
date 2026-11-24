// SPDX-License-Identifier: MIT
// Actual host bridge with intercepted HIP call; no device runtime or model.
#include <cassert>
#include <cstdio>
struct hipFuncAttributes { unsigned unused; };
constexpr int hipSuccess = 0;
static unsigned queries;
static int status;
#if defined(LIE_TEST_SSM_GROUP8_NULL_HANDLE)
extern "C" const void *const lie_ssm_group8_host_handle = nullptr;
#else
extern "C" const void *const lie_ssm_group8_host_handle = reinterpret_cast<const void *>(0x4120);
#endif
static int hipFuncGetAttributes(hipFuncAttributes *attrs, const void *pointer) {
    assert(attrs && pointer == static_cast<const void *>(&lie_ssm_group8_host_handle));
    assert(pointer != lie_ssm_group8_host_handle);
    ++queries;
    return status;
}
#define LIE_SSM_GROUP8_CPU_INTERCEPT 1
#include "../kernels/hip/qwen_flash/ssm_group8_residency.hip"
int main() {
#if defined(LIE_TEST_SSM_GROUP8_NULL_HANDLE)
    assert(!lie_hip_qwen_ssm_group8_resident() && queries == 0);
    std::puts("Actual SSM group8 residency bridge: null handle rejected before HIP query, CPU only");
#else
    assert(lie_hip_qwen_ssm_group8_resident() && queries == 1);
    status = 1; assert(!lie_hip_qwen_ssm_group8_resident() && queries == 2);
    status = -1; assert(!lie_hip_qwen_ssm_group8_resident() && queries == 3);
    std::puts("Actual SSM group8 residency bridge: exact saved handle, HIP failure propagated, CPU only");
#endif
}
