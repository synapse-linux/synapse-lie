/* SPDX-License-Identifier: MIT */
/* Private fixed BM128/BK2 producer/consumer coordinates; slots are eight bytes.
 * Callers use tid<256, part<2, wave<8, lane<32 and kb<2. No model data here. */
#ifndef LIE_Q2_PALETTE_STAGE_MAP_H
#define LIE_Q2_PALETTE_STAGE_MAP_H
#if defined(__HIPCC__)
#define LIE_Q2_PALETTE_INLINE __host__ __device__ __forceinline__
#else
#define LIE_Q2_PALETTE_INLINE static inline
#endif
LIE_Q2_PALETTE_INLINE unsigned lie_q2_palette_producer_slot(unsigned tid,
                                                          unsigned part) {
    return (2u * (tid & 1u) + part) * 128u + (tid >> 1u);
}
LIE_Q2_PALETTE_INLINE unsigned lie_q2_palette_consumer_slot(unsigned wave,
    unsigned lane, unsigned kb, unsigned part) {
    return (2u * kb + part) * 128u + wave * 16u + (lane & 15u);
}
#undef LIE_Q2_PALETTE_INLINE
#endif
