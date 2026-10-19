// SPDX-License-Identifier: MIT
#include "lie/hip_gpu_scratch.h"
#include <hip/hip_runtime.h>
#include <cstdio>
namespace {
lie_status result(hipError_t status, lie_error *e) {
    if (status == hipSuccess) return LIE_OK;
    if (e) std::snprintf(e->message, sizeof(e->message), "GPU scratch HIP error: %s",
                         hipGetErrorString(status));
    return LIE_BACKEND_FAILED;
}
lie_status select_device(void *, uint32_t device, lie_error *e) {
    int current = -1;
    hipError_t rc = hipGetDevice(&current);
    if (rc != hipSuccess) return result(rc, e);
    return result(current == static_cast<int>(device) ? hipSuccess :
                  hipSetDevice(static_cast<int>(device)), e);
}
lie_status drain(void *, uint32_t, lie_error *e) {
    return result(hipDeviceSynchronize(), e);
}
lie_status allocate(void *, size_t bytes, void **out, lie_error *e) {
    void *p = nullptr;
    hipError_t rc = hipMalloc(&p, bytes);
    if (rc == hipSuccess) *out = p;
    return result(rc, e);
}
lie_status release(void *, void *p, lie_error *e) {
    return result(hipFree(p), e);
}
}
extern "C" lie_status lie_hip_gpu_scratch_open(uint32_t device, void *stream,
    lie_gpu_scratch **out, lie_error *e) {
    const lie_gpu_scratch_operations ops{nullptr, select_device, drain, allocate, release};
    const lie_gpu_scratch_options options{LIE_GPU_SCRATCH_ABI, sizeof(lie_gpu_scratch_options), 0, {}};
    return lie_gpu_scratch_open(device, stream, &ops, &options, out, e);
}
