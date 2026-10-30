// SPDX-License-Identifier: MIT
// Integer-only echo through the exact typed original-Q8 load helpers.
#include "output-q8-buffer.hpp"
template<bool Buffered>
__global__ void LieOutputQ8TransportKernel(const uint8_t *input, uint8_t *output) {
  const uint32_t block = blockIdx.x * blockDim.x + threadIdx.x;
  if (block >= LIE_OUTPUT_Q8_BYTES / 34) return;
  const uint32_t offset = block * 34;
  uint16_t scale;
  uint4 lo, hi;
  if constexpr (Buffered) {
    const auto resource = lie_output_q8_buffer(input);
    scale = lie_output_q8_buffer_scale(resource, offset);
    lo = lie_output_q8_buffer_codes(resource, offset + 2);
    hi = lie_output_q8_buffer_codes(resource, offset + 18);
  } else {
    __builtin_memcpy(&scale, input + offset, 2);
    __builtin_memcpy(&lo, input + offset + 2, 16);
    __builtin_memcpy(&hi, input + offset + 18, 16);
  }
  __builtin_memcpy(output + offset, &scale, 2);
  __builtin_memcpy(output + offset + 2, &lo, 16);
  __builtin_memcpy(output + offset + 18, &hi, 16);
}
template __global__ void LieOutputQ8TransportKernel<false>(const uint8_t *, uint8_t *);
template __global__ void LieOutputQ8TransportKernel<true>(const uint8_t *, uint8_t *);
