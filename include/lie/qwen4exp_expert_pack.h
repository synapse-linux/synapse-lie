/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN4EXP_EXPERT_PACK_H
#define LIE_QWEN4EXP_EXPERT_PACK_H
#include "lie/executor.h"
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Lossless adaptation of the DGX Spark expert4 32-row/32-lane tile order.
 * GGUF IQ2_XXS and Q2_K blocks stay encoded; no coefficients are cast.
 * IQ2 pair tile per K256: 128 scale bytes followed by eight group32 planes,
 * each containing gate then up, 32 rows x 8 bytes (codes and sign/scale aux).
 * Q2 tile per K256: 128 d/dmin bytes, then 16 group16 planes, each containing
 * 32 scale/min bytes and 32 x 4 packed-code bytes. A 32-row tile includes
 * only the physical K blocks; callers retain the logical down width.
 * Row order inside planes follows Geo's 32 lanes: row=j*8+lane/4,
 * fragment=lane%4. This permits contiguous lane/quad loads in SP03/04/06. */
/* Expanded IQ2 is a distinct transient representation, not Q4 quantization.
 * Each12416-byte tile retains the exact4224-byte SP02 prefix, then8192 bytes
 * of decoded signed-magnitude nibbles. For each group32, gate/up matrix and
 * row,16 bytes encode32 weights: magnitude selector0/1/2 ->8/25/43, sign
 * in bit2. Bit3 of the first four nibbles repeats the four group-scale bits;
 * other bit3 positions are zero. Original scale fields remain in the prefix.
 * This allows table-free DS4-style four-value decode and exact byte inverse.
 * Existing consumers must not interpret this kind as the4224-byte format. */
typedef enum {
    LIE_EXPERT_PACK_IQ2_PAIR=1,
    LIE_EXPERT_PACK_Q2_DOWN=2,
    LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED=3
} lie_expert_pack_kind;
enum {
    LIE_EXPERT_IQ2_TILE_BYTES=4224,
    LIE_EXPERT_IQ2_EXPANDED_TILE_BYTES=12416
};
/* Zero keeps the original packed ABI default. No extent-based inference. */
static inline uint32_t lie_expert_iq2_pair_tile_bytes(uint32_t kind) {
    return !kind || kind==LIE_EXPERT_PACK_IQ2_PAIR?LIE_EXPERT_IQ2_TILE_BYTES:
        kind==LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED?LIE_EXPERT_IQ2_EXPANDED_TILE_BYTES:0u;
}
typedef struct {
    uint32_t kind,n,k,logical_k,blocks_k,tiles_n;
    uint64_t source_bytes,packed_bytes,host_staging_bytes;
} lie_expert_pack_layout;
lie_status lie_expert_pack_plan(uint32_t kind,uint32_t n,uint32_t physical_k,
    uint32_t logical_k,lie_expert_pack_layout *,lie_error *);
lie_status lie_expert_pack(const lie_expert_pack_layout *,const void *source0,
    const void *source1,void *packed,size_t packed_bytes,lie_error *);
/* Exact byte inverse, used for qualification and import diagnostics. */
lie_status lie_expert_unpack(const lie_expert_pack_layout *,const void *packed,
    size_t packed_bytes,void *source0,void *source1,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
