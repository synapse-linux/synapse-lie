// SPDX-License-Identifier: MIT
#include <hip/hip_runtime.h>
#include "hc-up-panel-probe.h"
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__ && !defined(__gfx1151__)
#error "Private HC-up panel qualification requires gfx1151"
#endif
namespace lie::qwen_hip::hc_panel {
// Copy raw uint16 payloads through aligned uint4 packets. No floating-point
// load, conversion, rounding or arithmetic participates in the permutation.
__launch_bounds__(256) __global__ void HcUpPanelPackKernel(
    const std::uint16_t *__restrict__ original,std::uint16_t *__restrict__ packed) {
    const unsigned vector=blockIdx.x*blockDim.x+threadIdx.x;
    constexpr unsigned count=LIE_HC_UP_PANEL_ELEMENTS/8;
    if (vector>=count) return;
    reinterpret_cast<uint4 *>(packed)[vector]=
        *reinterpret_cast<const uint4 *>(original+lie_hcp_pack_native_vector(vector));
}
}
extern "C" const void *lie_qualify_hcp_pack_function(void) {
    return reinterpret_cast<const void *>(lie::qwen_hip::hc_panel::HcUpPanelPackKernel);
}
extern "C" bool lie_qualify_hcp_launch_pack(const lie_hcp_pack *b,void *stream) {
    hipLaunchKernelGGL(lie::qwen_hip::hc_panel::HcUpPanelPackKernel,dim3(1600),
        dim3(256),0,static_cast<hipStream_t>(stream),
        static_cast<const std::uint16_t *>(b->original.data),
        static_cast<std::uint16_t *>(b->packed.data));
    return hipGetLastError()==hipSuccess;
}
