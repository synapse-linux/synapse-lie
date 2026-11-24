// SPDX-License-Identifier: MIT
// Intercept the actual linked host bridge with the actual imported key object.
#include <hip/hip_runtime.h>
#include <cassert>
#include <cstdio>
extern "C" const void *lie_q8_cu_mode_host_key;
extern "C" int lie_q8_cu_mode_model_resident(void);
static unsigned calls;
static int defect;
extern "C" hipError_t hipFuncGetAttributes(hipFuncAttributes *out,const void *key) {
    ++calls;
    if(key!=static_cast<const void *>(&lie_q8_cu_mode_host_key))return hipErrorInvalidDeviceFunction;
    if(defect==1)return hipErrorInvalidDeviceFunction;
    *out={};out->maxThreadsPerBlock=defect==2?32:64;out->sharedSizeBytes=defect==3?0:2560;
    return hipSuccess;
}
int main() {
    assert(lie_q8_cu_mode_host_key!=static_cast<const void *>(&lie_q8_cu_mode_host_key));
    for(defect=0;defect<4;++defect)
        assert(lie_q8_cu_mode_model_resident()==(defect?-3:0));
    hipFuncAttributes attributes{};
    assert(hipFuncGetAttributes(&attributes,lie_q8_cu_mode_host_key)==hipErrorInvalidDeviceFunction);
    assert(calls==5);
    std::puts("{\"passed\":true,\"GPU_used\":false,\"actual_linked_key_address\":true,\"old_stored_value_refused\":true,\"sticky_errors\":3}");
}
