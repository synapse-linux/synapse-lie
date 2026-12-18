/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_GDN_PAIR_H
#define LIE_QWEN_GDN_PAIR_H
#include "lie/qwen_recurrent.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Private, single-owner metadata. Slot numbers 1 and 2 denote disjoint
 * compact updates inside a full row-zero snapshot. Zero means absent.
 * While issued, the previous update may still be read by device work.
 * No update or device pointer enters a persisted snapshot. */
typedef struct lie_qwen_gdn_pair {
    uint8_t pending;
    uint8_t issued;
} lie_qwen_gdn_pair;

/* Numerical shape only. The caller also checks the executor policy and
 * requires exactly two speculative positions on every participating row. */
bool lie_qwen_gdn_pair_group_shape(uint32_t count, uint32_t rows, uint32_t k_heads,
                                   uint32_t v_heads, uint32_t dim, uint32_t kernel);
/* Keep the original eight-session predicate for existing callers. */
bool lie_qwen_gdn_pair_shape(uint32_t count, uint32_t rows, uint32_t k_heads,
                             uint32_t v_heads, uint32_t dim, uint32_t kernel);
bool lie_qwen_gdn_pair_begin(lie_qwen_gdn_pair *pair, const lie_qwen_linear_state *layers,
                             size_t count);
bool lie_qwen_gdn_pair_bind(const lie_qwen_gdn_pair *pair, const lie_qwen_linear_state *layer,
                            lie_qwen_rollback_rows *views);
/* Commit after the complete target and all required history recovery succeed.
 * An interrupted issue may only be discarded with its entire session state. */
bool lie_qwen_gdn_pair_finish(lie_qwen_gdn_pair *pair, uint32_t keep);

/* This callback enqueues the existing two-position restore with the live
 * state as both the initial matrix and destination. The owner drains once,
 * including after partial failure. Never retry a partially applied delta. */
typedef bool (*lie_qwen_gdn_apply)(void *ctx, float *state, lie_qwen_rollback_rows rows);
bool lie_qwen_gdn_pair_flush(lie_qwen_gdn_pair *pair, const lie_qwen_linear_state *layers,
                             size_t count, void *ctx, lie_qwen_gdn_apply apply,
                             lie_qwen_restore_wait wait);
#ifdef __cplusplus
}
#endif
#endif
