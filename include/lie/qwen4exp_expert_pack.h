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
typedef enum { LIE_EXPERT_PACK_IQ2_PAIR=1, LIE_EXPERT_PACK_Q2_DOWN=2 } lie_expert_pack_kind;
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
