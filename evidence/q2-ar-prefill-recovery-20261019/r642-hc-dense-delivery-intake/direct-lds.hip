// SPDX-License-Identifier: MIT
// Compilation capability probe only; this kernel is never launched.
#include <hip/hip_runtime.h>

#ifndef LIE_PROBE_DIRECT
#define LIE_PROBE_DIRECT 1
#endif

extern "C" __global__ void lie_probe_direct_lds(const unsigned* input,
                                              unsigned* output) {
  __shared__ unsigned tile[32];
  using LdsVoid = void __attribute__((address_space(3)));
#if LIE_PROBE_DIRECT
  __builtin_amdgcn_load_to_lds(const_cast<unsigned*>(input + threadIdx.x),
                                  (LdsVoid*)tile, 4, 0, 0);
#else
  tile[threadIdx.x] = input[threadIdx.x];
#endif
  __syncthreads();
  output[threadIdx.x] = tile[threadIdx.x];
}
