// SPDX-License-Identifier: MIT
// Private gfx1151 comparison: original raw-buffer addresses and value widths.
#ifndef LIE_QUALIFY_SSM_WEIGHT_STREAM_LOADS_HPP
#define LIE_QUALIFY_SSM_WEIGHT_STREAM_LOADS_HPP

#ifndef LIE_SSM_WEIGHT_STREAM_DEVICE
#error "Bind the private helper's device qualifier explicitly"
#endif
#if defined(__AMDGCN__) && !defined(__gfx1151__)
#error "The private SSM cache-policy comparison is restricted to gfx1151"
#endif

// On pre-GFX12, aux bit 1 is SLC; bit 0 (GLC) and bit 2 (DLC) stay zero.
// This does not change the resource descriptor, offset, memory ordering,
// operand representation or number of requested bytes. It does not establish
// physical cache traffic or a performance benefit.
template<unsigned Aux>
LIE_SSM_WEIGHT_STREAM_DEVICE static inline __UINT16_TYPE__
lie_ssm_weight_stream_scale(__amdgpu_buffer_rsrc_t resource,
                           __UINT32_TYPE__ offset) {
  static_assert(Aux == 0 || Aux == 2, "Only native or SLC-only is admitted");
  return static_cast<__UINT16_TYPE__>(
      __builtin_amdgcn_raw_buffer_load_b16(resource, offset, 0, Aux));
}

template<unsigned Aux>
LIE_SSM_WEIGHT_STREAM_DEVICE static inline uint4
lie_ssm_weight_stream_codes(__amdgpu_buffer_rsrc_t resource,
                           __UINT32_TYPE__ offset) {
  static_assert(Aux == 0 || Aux == 2, "Only native or SLC-only is admitted");
  const auto value =
      __builtin_amdgcn_raw_buffer_load_b128(resource, offset, 0, Aux);
  return __builtin_bit_cast(uint4, value);
}
#endif
