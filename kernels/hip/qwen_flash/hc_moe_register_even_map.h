/* SPDX-License-Identifier: MIT */
#ifndef LIE_HC_MOE_REGISTER_EVEN_MAP_H
#define LIE_HC_MOE_REGISTER_EVEN_MAP_H
#if defined(__HIPCC__)
#define LIE_HMN_MAP_DEVICE __host__ __device__
#else
#define LIE_HMN_MAP_DEVICE
#endif
/* Private to the hidden2560, four-stream, 256-thread numerical fixture. */
static LIE_HMN_MAP_DEVICE inline unsigned lie_hmn_even_chunk(
    unsigned stream, unsigned part) {
  return part + (stream == 2u ? 5u : 0u);
}
static LIE_HMN_MAP_DEVICE inline unsigned lie_hmn_odd_offset(
    unsigned stream, unsigned dimension) {
  return (stream >> 1u) * 2560u + dimension;
}
#undef LIE_HMN_MAP_DEVICE
#endif
