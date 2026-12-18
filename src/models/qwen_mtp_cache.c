/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Gufo contributors; Synapse adaptations. */
#include "lie/qwen_mtp_cache.h"

bool lie_qwen_mtp_hidden_scratch_rows(uint32_t tokens, uint32_t streams,
                                     uint32_t *out) {
    if (!out || !tokens || !streams ||
        tokens > ((uint32_t)INT32_MAX - 7u) / streams)
        return false;
    const uint32_t rows = tokens * streams;
    *out = (rows + 7u) / 8u * 8u;
    return true;
}

bool lie_qwen_mtp_cache_plan_make(const lie_qwen_mtp_cache_request *r,
                                lie_qwen_mtp_cache_plan *out) {
    if (!r || !out || !r->rows || r->rows > r->max_batch ||
        !r->compress_ratio || r->position > r->max_context ||
        r->rows > r->max_context - r->position || r->hidden_row < -1 ||
        r->pooled_blocks > r->position / r->compress_ratio)
        return false;
    if (r->hidden_row < 0) {
        if (r->rows != 1 || !r->residual_valid || r->position == 0)
            return false;
    } else {
        const uint32_t first = (uint32_t)r->hidden_row;
        if (first > r->hidden_capacity ||
            r->rows > r->hidden_capacity - first)
            return false;
    }
    if (r->kv_only && (r->hidden_row < 0 || r->token_output ||
                      r->candidates_output || r->trace_output))
        return false;
    const uint32_t next = r->position + r->rows;
    const uint32_t complete = next / r->compress_ratio;
    *out = (lie_qwen_mtp_cache_plan){next, complete,
                                  complete - r->pooled_blocks, !r->kv_only};
    return true;
}

bool lie_qwen_mtp_batch_kv_view(uint32_t sessions, bool stacked_q8,
                              uint32_t cols, uint32_t rows,
                              uint32_t q_dim, uint32_t kv_dim,
                              lie_qwen_mtp_kv_view *out) {
    if (!out || !stacked_q8 || sessions < 2 || sessions > 8 ||
        cols != 2560 || q_dim != 6144 || kv_dim != 512 ||
        rows != 2 * (q_dim + kv_dim))
        return false;
    *out = (lie_qwen_mtp_kv_view){2 * q_dim * (cols / 32) * 34, 2 * kv_dim};
    return true;
}

bool lie_qwen_mtp_cache_can_export(uint32_t target, uint32_t predictor,
                                   uint32_t kept, bool cache_only) {
    if (!cache_only) return true;
    return kept <= target && predictor < target && target - predictor <= kept;
}

bool lie_qwen_mtp_residual_after_rewind(bool valid, uint32_t old_position,
                                      uint32_t new_position) {
    return valid && new_position != 0 && old_position == new_position;
}

bool lie_qwen_mtp_residual_snapshot_valid(bool enabled, uint32_t position,
                                        uint32_t valid) {
    return valid <= 1 && (!valid || (enabled && position != 0)) &&
           (enabled || position == 0);
}
