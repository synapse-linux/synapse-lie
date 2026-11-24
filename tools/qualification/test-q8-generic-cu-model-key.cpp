// SPDX-License-Identifier: MIT
// Actual imported HIP host key and host-only bridge; record the HIP API call.
#include <hip/hip_runtime.h>
#include <cassert>
#include <cstdio>
extern "C" const void *lie_qwen_q8_generic_cu_host_key;
extern "C" int lie_hip_qwen_q8_generic_cu_resident(void);
static unsigned calls;
static unsigned defect;
extern "C" hipError_t hipFuncGetAttributes(hipFuncAttributes *out,const void *key) {
    ++calls;
    if(key!=static_cast<const void *>(&lie_qwen_q8_generic_cu_host_key)||defect==1)
        return hipErrorInvalidDeviceFunction;
    *out={};out->maxThreadsPerBlock=defect==2?64:32;
    out->sharedSizeBytes=defect==3?4:0;
    return hipSuccess;
}
int main() {
    assert(lie_qwen_q8_generic_cu_host_key!=
        static_cast<const void *>(&lie_qwen_q8_generic_cu_host_key));
    for(defect=0;defect<4;++defect)
        assert(lie_hip_qwen_q8_generic_cu_resident()==(defect?-3:0));
    hipFuncAttributes attributes{};
    assert(hipFuncGetAttributes(&attributes,lie_qwen_q8_generic_cu_host_key)==
        hipErrorInvalidDeviceFunction);
    assert(calls==5);
    std::puts("{\"passed\":true,\"GPU_used\":false,\"actual_linked_key_address\":true,"
        "\"stored_value_refused\":true,\"resource_or_status_defects_refused\":3}");
}
