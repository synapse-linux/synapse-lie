/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_MTP_CACHE_H
#define LIE_QWEN_MTP_CACHE_H
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Known trunk rows can build predictor KV without producing a recursive
 * residual. Only a completed full predictor forward makes that residual valid.
 * Derived from Gufo a38917ab, MIT; see third_party/gufo/qwen-mtp-cache-replay.json. */
typedef struct lie_qwen_mtp_cache_request {
    uint32_t rows, max_batch, hidden_capacity;
    uint32_t position, max_context, pooled_blocks, compress_ratio;
    int32_t hidden_row;
    bool residual_valid, kv_only, token_output, candidates_output, trace_output;
} lie_qwen_mtp_cache_request;

typedef struct lie_qwen_mtp_cache_plan {
    uint32_t next_position, complete_blocks, pool_blocks;
    bool residual_after_success;
} lie_qwen_mtp_cache_plan;

/* Refusal leaves out unchanged. No device work or state mutation. */
bool lie_qwen_mtp_cache_plan_make(const lie_qwen_mtp_cache_request *request,
                                lie_qwen_mtp_cache_plan *out);
/* Original Flash Next stacked [Q,gate,K,V] only. Each Q8_0 row is
 * independently blocked. A miss keeps the ordinary predictor body. */
typedef struct lie_qwen_mtp_kv_view {
    uint32_t offset_bytes, rows;
} lie_qwen_mtp_kv_view;
bool lie_qwen_mtp_batch_kv_view(uint32_t sessions, bool stacked_q8,
                              uint32_t cols, uint32_t rows,
                              uint32_t q_dim, uint32_t kv_dim,
                              lie_qwen_mtp_kv_view *out);
/* After a cache-only advance the next committed anchor must leave at
 * least one retained target row to rebuild the predictor residual. */
bool lie_qwen_mtp_cache_can_export(uint32_t target, uint32_t predictor,
                                   uint32_t kept, bool cache_only);
bool lie_qwen_mtp_residual_after_rewind(bool valid, uint32_t old_position,
                                      uint32_t new_position);
bool lie_qwen_mtp_residual_snapshot_valid(bool enabled, uint32_t position,
                                        uint32_t valid);
/* Rows consumed by the flattened hidden projection, padded to eight for
 * quantized staging. Refuses invalid/overflowing signed backend dimensions;
 * refusal leaves out unchanged. This is capacity, not a changed GEMM shape. */
bool lie_qwen_mtp_hidden_scratch_rows(uint32_t tokens, uint32_t streams,
                                     uint32_t *out);
#ifdef __cplusplus
}
#endif
#endif
