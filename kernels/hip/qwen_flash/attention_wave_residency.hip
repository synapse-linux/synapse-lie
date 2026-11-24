// SPDX-License-Identifier: MIT
// Host-only numerical bridge: reference the already-qualified kernel object.
// No device body, allocation, stream wait or retained runtime state is added.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
namespace lie::qwen_hip::attention {
template<std::uint32_t QueryRows,std::uint32_t Keys,bool PackHeads,
         bool LateV,std::uint32_t MaskCapacity>
__global__ void WmmaWaveOwnedKAttentionKernel(
    const float*,const float*,const __half*,const __half*,const std::uint32_t*,
    std::uint32_t,float*,std::uint32_t,std::uint32_t,std::uint32_t);
extern template __global__ void WmmaWaveOwnedKAttentionKernel<4,16,true,true,2048>(
    const float*,const float*,const __half*,const __half*,const std::uint32_t*,
    std::uint32_t,float*,std::uint32_t,std::uint32_t,std::uint32_t);
}
extern "C" bool lie_hip_qwen_attention_wave_staging_resident(void) {
    using namespace lie::qwen_hip::attention;
    hipFuncAttributes attributes{};
    return hipFuncGetAttributes(&attributes,reinterpret_cast<const void*>(
        WmmaWaveOwnedKAttentionKernel<4,16,true,true,2048>))==hipSuccess;
}
