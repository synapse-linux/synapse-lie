/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_CAPACITY_H
#define LIE_QWEN_CAPACITY_H
#include "lie/capacity.h"
#include "lie/qwen_model_weights.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {uint32_t streams,depth,prefill_rows,kv_bits;} lie_qwen_capacity_options;
/* Original indexed MLX world1 estimates, not actual allocator reservations.
 * All coefficients are immutable metadata; no borrowed model pointer. */
typedef struct {
    uint64_t fixed_bytes,prefill_row_bytes,kv_per_slot,index_per_slot;
    uint64_t scratch_multiplier,scratch_heads,scratch_extra;
    uint32_t streams,reserve,ratio,budget,first;
} lie_qwen_capacity_geometry;
/* Header-only indexed_weights + estimate_weights, including 64-row code
 * padding, F32 norm/A_log/dt_bias estimates, optional full duplicate head,
 * mapped payload and original shared numeric layers/blocks group keys. */
lie_status lie_qwen_capacity_weight_plan(const lie_qwen_model_weights *,uint32_t mtp,lie_capacity_weights *,lie_error *);
/* Original gdn_geometry(indexed=True,kept=KEEP_SERIAL+1) for streams1 or
 * indexed_stream_geometry(keep=KEEP) for streams>1. KV bits are 4/8/16. */
lie_status lie_qwen_capacity_geometry_plan(const lie_qwen_mlx_config *,const lie_qwen_capacity_options *,lie_qwen_capacity_geometry *,lie_error *);
lie_status lie_qwen_capacity_bytes_at(const void *geometry,uint64_t slots,uint64_t *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
