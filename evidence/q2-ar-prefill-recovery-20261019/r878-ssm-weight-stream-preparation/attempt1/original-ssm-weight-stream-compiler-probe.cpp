// SPDX-License-Identifier: MIT
// Freestanding compiler witness only. No HIP SDK, runtime, launch or execution.
// The POD supplies the real helper's 128-bit representation without a HIP shim.
struct uint4 { unsigned x, y, z, w; };
static_assert(sizeof(uint4) == 16);
#define LIE_SSM_WEIGHT_STREAM_DEVICE __attribute__((always_inline))
#include "ssm-weight-stream-loads.hpp"
#undef LIE_SSM_WEIGHT_STREAM_DEVICE

#ifndef LIE_SSM_STREAM_TEST_AUX
#define LIE_SSM_STREAM_TEST_AUX 2
#endif

extern "C" __attribute__((noinline)) unsigned
ssm_stream_scale_native(__amdgpu_buffer_rsrc_t resource, unsigned offset) {
  return lie_ssm_weight_stream_scale<0>(resource, offset);
}
extern "C" __attribute__((noinline)) unsigned
ssm_stream_scale_candidate(__amdgpu_buffer_rsrc_t resource, unsigned offset) {
  return lie_ssm_weight_stream_scale<LIE_SSM_STREAM_TEST_AUX>(resource, offset);
}
extern "C" __attribute__((noinline)) uint4
ssm_stream_codes_native(__amdgpu_buffer_rsrc_t resource, unsigned offset) {
  return lie_ssm_weight_stream_codes<0>(resource, offset);
}
extern "C" __attribute__((noinline)) uint4
ssm_stream_codes_candidate(__amdgpu_buffer_rsrc_t resource, unsigned offset) {
  return lie_ssm_weight_stream_codes<LIE_SSM_STREAM_TEST_AUX>(resource, offset);
}
