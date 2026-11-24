// SPDX-License-Identifier: MIT
// Compiler-only raw-byte transport probes; no model or host launch entry.
#include "ssm-q8-buffer-load.hpp"

template<bool Buffered>
__global__ __launch_bounds__(256) void LieSsmQ8AddressCompileProbe(
    const uint8_t *__restrict__ source,uint8_t *__restrict__ output) {
  const uint32_t block=blockIdx.x*blockDim.x+threadIdx.x;
  if (block>=LIE_SSM_Q8_ROWS*LIE_SSM_Q8_K32) return;
  const uint32_t offset=block*LIE_SSM_Q8_BLOCK_BYTES;
  uint16_t scale;
  uint4 first,second;
  if constexpr (Buffered) {
    const auto resource=lie_ssm_q8_buffer(source);
    scale=lie_ssm_q8_buffer_scale(resource,offset);
    first=lie_ssm_q8_buffer_codes(resource,offset+2);
    second=lie_ssm_q8_buffer_codes(resource,offset+18);
  } else {
    __builtin_memcpy(&scale,source+offset,2);
    __builtin_memcpy(&first,source+offset+2,16);
    __builtin_memcpy(&second,source+offset+18,16);
  }
  __builtin_memcpy(output+offset,&scale,2);
  __builtin_memcpy(output+offset+2,&first,16);
  __builtin_memcpy(output+offset+18,&second,16);
}
template __global__ void LieSsmQ8AddressCompileProbe<false>(const uint8_t *,uint8_t *);
template __global__ void LieSsmQ8AddressCompileProbe<true>(const uint8_t *,uint8_t *);
