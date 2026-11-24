/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_resident.h"
#include <hip/hip_runtime_api.h>
#include <stdio.h>

static lie_status copy_fixed(void *unused, void *device, const void *src, size_t bytes, lie_error *error) {
    (void)unused;
    const hipError_t rc = hipMemcpy(device, src, bytes, hipMemcpyHostToDevice);
    if (rc == hipSuccess)
        return LIE_OK;
    if (error)
        snprintf(error->message, sizeof(error->message), "DeepSeek V4.1 fixed weight upload: %s", hipGetErrorString(rc));
    return LIE_BACKEND_FAILED;
}

lie_status lie_hip_deepseek41_resident_load(const lie_deepseek41_resident_plan *p,
    lie_deepseek41_device_span arena, void *staging, size_t staging_bytes,
    lie_deepseek41_resident_binding *out, lie_error *error) {
    return lie_deepseek41_resident_load(p, arena, staging, staging_bytes, copy_fixed, NULL, out, error);
}
