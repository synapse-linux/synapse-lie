/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_HC_REGISTER_EPILOGUE_MAP_H
#define LIE_HIP_QWEN_HC_REGISTER_EPILOGUE_MAP_H
#if defined(__HIPCC__)
#define LIE_HCR_HD __host__ __device__
#else
#define LIE_HCR_HD
#endif
/* A wave owns 64 gate rows: four tiles, each yielding four hidden values.
 * Each half-wave owns two tiles. The other half supplies the other two gate
 * streams through a wave32 exchange, never through a cross-wave shuffle. */
LIE_HCR_HD static inline unsigned lie_hcr_owner_half(unsigned tile) {
  return tile & 1u;
}
LIE_HCR_HD static inline unsigned lie_hcr_acc_index(unsigned stream,
                                                  unsigned element) {
  return 2u * element + (stream >> 1u);
}
LIE_HCR_HD static inline unsigned lie_hcr_source_lane(unsigned lane,
                                                    unsigned stream) {
  return (lane & 15u) + 16u * (stream & 1u);
}
#undef LIE_HCR_HD
#endif
