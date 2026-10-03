// SPDX-License-Identifier: MIT
// Observable HC reduction order of the independently imported TensorFold
// 191188075bca56a7c71074a79375eb4c1cb22e1c numerical path.
// Copyright (c) 2026 TensorFold contributors; third_party/TensorFold-LICENSE.
// Native CUDA collectives and checked C17 integration: Synapse contributors.
#pragma once
#include <cuda_runtime.h>

namespace lie_hc_reduction {
// The original compiled HC norm uses div.full, a separate epsilon addition,
// sqrt.approx.ftz, then div.full. CUDA sqrtf/division defaults use a different
// instruction contract and can cross a BF16 midpoint on the same inputs.
__device__ __forceinline__ float inverse_rms(float total,unsigned dims,float epsilon) {
    float mean,root,inverse;
    asm("div.full.f32 %0, %1, %2;" : "=f"(mean) : "f"(total), "f"((float)dims));
    mean=__fadd_rn(epsilon,mean);
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(root) : "f"(mean));
    asm("div.full.f32 %0, %1, %2;" : "=f"(inverse) : "f"(1.f), "f"(root));
    return inverse;
}
// Four adjacent elements belong to each original lane. Its sequential sum
// precedes the eight-lane butterfly. Only lanes divisible by four return a
// defined group32 sum; callers store the warp leader's result.
__device__ __forceinline__ float sum32_leader(float value) {
    const unsigned mask=0xffffffffu,lane=threadIdx.x&31;
    float one=__shfl_down_sync(mask,value,1);
    float two=__shfl_down_sync(mask,value,2);
    float three=__shfl_down_sync(mask,value,3);
    float total=0;
    if (!(lane&3)) total=__fadd_rn(__fadd_rn(__fadd_rn(value,one),two),three);
    for (unsigned offset=16;offset>=4;offset/=2)
        total=__fadd_rn(total,__shfl_xor_sync(mask,total,offset));
    return total;
}
}
