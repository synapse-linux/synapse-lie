// SPDX-License-Identifier: MIT
// Compile-only resource probe. It has no launch wrapper or model caller.
// Accepted code-object metadata is not device execution or a hardware limit.
#include <hip/hip_runtime.h>
#include <cstdint>

#ifndef LIE_LDS_COMPILER_PROBE_BYTES
#error "An explicit requested LDS byte count is required"
#endif
static_assert(LIE_LDS_COMPILER_PROBE_BYTES >= 49152 &&
              LIE_LDS_COMPILER_PROBE_BYTES % 16 == 0);

extern "C" __launch_bounds__(256) __global__ void
lie_qualify_lds_compiler_envelope(std::uint32_t* output,
                                const std::uint32_t* input,
                                std::uint32_t index) {
  constexpr unsigned count = LIE_LDS_COMPILER_PROBE_BYTES / sizeof(std::uint32_t);
  __shared__ __attribute__((aligned(16))) volatile std::uint32_t stage[count];
  for (unsigned i = threadIdx.x; i < count; i += blockDim.x)
    stage[i] = input[i];
  __syncthreads();
  output[threadIdx.x] = stage[(index % count + threadIdx.x) % count];
}
