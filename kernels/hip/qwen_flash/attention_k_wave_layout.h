/* SPDX-License-Identifier: MIT */
/* Integer ownership map for the Gufo-f783fedb-derived attention LDS layout.
 * This does not load tensors or change floating-point arithmetic. Private
 * qualification only: 256 threads, wave32, 16 keys, d256, K stride264 and
 * transposed-V stride24. Kernel integration and GPU qualification are pending. */
#ifndef LIE_HIP_QWEN_ATTENTION_K_WAVE_LAYOUT_H
#define LIE_HIP_QWEN_ATTENTION_K_WAVE_LAYOUT_H
#include <stdint.h>

enum {
    LIE_ATTN_K_STAGE_THREADS=256,
    LIE_ATTN_K_STAGE_PACKETS_PER_THREAD=2,
    LIE_ATTN_K_STAGE_PACKET_HALVES=8,
    LIE_ATTN_K_STAGE_KEYS=16,
    LIE_ATTN_K_STAGE_DIM=256,
    LIE_ATTN_K_STAGE_K_STRIDE=264,
    LIE_ATTN_K_STAGE_V_STRIDE=24
};
#if defined(__HIPCC__)
#define LIE_ATTN_K_LAYOUT_INLINE static __host__ __device__ __forceinline__
#else
#define LIE_ATTN_K_LAYOUT_INLINE static inline
#endif

/* Return an eight-half LDS packet, not a tensor index. In these units K has
 * 33 packets per row, of which the first32 contain data. V has three packets
 * per dimension, of which the first two are read by PV. PV's read owner is
 * (packet/48)%8. Waves0..2 own64 live K packets; waves3..7 own32 each and receive
 * another32 packets from V padding, which no PV wave reads. All512 K packets
 * are assigned once. No lookup table, extra K/V requests or LDS is required. */
LIE_ATTN_K_LAYOUT_INLINE uint32_t lie_attn_k_wave_packet(uint32_t tid,uint32_t packet) {
    if(tid>=LIE_ATTN_K_STAGE_THREADS||packet>=LIE_ATTN_K_STAGE_PACKETS_PER_THREAD)
        return UINT32_MAX;
    const uint32_t wave=tid>>5;
    const uint32_t lane=tid&31u;
    if(wave<3u||packet==0u)
        return (wave+packet*8u)*48u+3u*(lane>>1)+(lane&1u);
    /* V-padding packet3*t+2 excludes K-padding packet33*r+32. Ten valid
     * padding packets out of each eleven t values give exactly160 packets. */
    const uint32_t index=(wave-3u)*32u+lane;
    const uint32_t t=(index/10u)*11u+index%10u;
    return 3u*t+2u;
}
#undef LIE_ATTN_K_LAYOUT_INLINE
#endif
