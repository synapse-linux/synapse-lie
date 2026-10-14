/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_CAPACITY_H
#define LIE_QWEN_CAPACITY_H
#include "lie/capacity.h"
#include "lie/qwen_model_weights.h"
#include "lie/qwen_modelopt_text_weights.h"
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
/* Original indexed_weights(mapped_tables): SSD table payload is neither
 * resident nor mapped and is omitted, rather than charged as GPU weights. */
lie_status lie_qwen_capacity_weight_plan_storage(const lie_qwen_model_weights *,uint32_t mtp,uint32_t mapped_tables,lie_capacity_weights *,lie_error *);
/* Pinned indexed_weights(world=1, mtp=False, mapped_tables=True) applied to
 * the validated ModelOpt text catalogue. Metadata only; no shard payload,
 * GPU allocation or CPU model forward. The Python serial recipe has no draft
 * head and maps its n-gram tables. */
lie_status lie_qwen_capacity_modelopt_weight_plan(const lie_qwen_modelopt_text_weights *,
    lie_capacity_weights *,lie_error *);
lie_status lie_qwen_capacity_modelopt_weight_plan_storage(const lie_qwen_modelopt_text_weights *,
    uint32_t mapped_tables,lie_capacity_weights *,lie_error *);
/* Additional resident BF16 group scales and both prompt/decode-MoE row
 * scratch allocations required by ModelOpt's opt-in FP8 prompt branch. The
 * default BF16 estimate is unchanged. No tensor payload or GPU work. */
lie_status lie_qwen_capacity_modelopt_fp8_extra(const lie_qwen_modelopt_text_weights *,
    uint32_t prefill_rows,uint32_t decode_rows,
    uint64_t *resident_bytes,uint64_t *scratch_bytes,lie_error *);
/* Original gdn_geometry(indexed=True,kept=KEEP_SERIAL+1) for streams1 or
 * indexed_stream_geometry(keep=KEEP) for streams>1. KV bits are 4/8/16. */
lie_status lie_qwen_capacity_geometry_plan(const lie_qwen_mlx_config *,const lie_qwen_capacity_options *,lie_qwen_capacity_geometry *,lie_error *);
lie_status lie_qwen_capacity_bytes_at(const void *geometry,uint64_t slots,uint64_t *,lie_error *);
typedef struct {uint32_t capability_major,capability_minor,world,vision,fp8,affine;} lie_qwen_capacity_prompt_options;
typedef struct {
    uint32_t prefill_rows,expanded;
    uint64_t workspace_bytes;
    lie_capacity_receipt receipt;
} lie_qwen_capacity_prompt_choice;
/* Original TENSORFOLD_PREFILL_ROWS value parsing, without getenv: blank selects
 * automatic baseline of 2048 rows; explicit ASCII decimal selects 256..16384.
 * Leading/trailing ASCII whitespace is trimmed. Destinations must be disjoint.
 * Failure leaves them unchanged. No environment or resource operation. */
lie_status lie_qwen_capacity_prefill_rows_parse(const char *,uint32_t *rows,uint32_t *explicit_rows,lie_error *);
/* Original prompt_plan.choose: a receipt/geometry at 2048 rows can spend spare
 * budget on 4096 idle rows for the measured GB10 MLX shape. Preserves the chosen
 * window, rank/page-retention/restart decision; only workspace/peak estimates
 * grow. Explicit row overrides bypass this function. Failure preserves output;
 * metadata-only, no SDK observation or allocation. */
lie_status lie_qwen_capacity_prompt_choose(const lie_qwen_mlx_config *,const lie_qwen_capacity_geometry *,
    const lie_qwen_capacity_prompt_options *,const lie_capacity_receipt *,lie_qwen_capacity_prompt_choice *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
