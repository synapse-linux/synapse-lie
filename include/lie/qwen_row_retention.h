/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_ROW_RETENTION_H
#define LIE_QWEN_ROW_RETENTION_H
#include "lie/qwen_preparation.h"
#include "lie/row_request_retention.h"
#if defined(LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC) && LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_QWEN_ROW_RETENTION_ENV "LIE_QWEN_PLE_CONTEXT_RETENTION"
typedef enum {
    LIE_QWEN_ROW_PHASE_UNKNOWN,
    LIE_QWEN_ROW_PHASE_PREFILL,
    LIE_QWEN_ROW_PHASE_AR,
    LIE_QWEN_ROW_PHASE_VERIFY
} lie_qwen_row_phase;
typedef struct {
    uint32_t phase, configured_width;
    bool mtp, vision;
} lie_qwen_row_retention_scope;
typedef struct {
    bool supported, enabled;
    uint32_t chunk, min_end, max_end;
    uint64_t row_end;
    size_t minimum_unique_rows;
} lie_qwen_row_retention_policy;
typedef struct {
    bool configured;
    lie_qwen_row_retention_policy policy;
    uint64_t limited_plans, native_plans;
    uint64_t limited_contexts[2], native_contexts[2];
} lie_qwen_row_retention_info;
/* Pure private-plan construction. Unsupported schemas/resources/targets are
 * native fallbacks. Invalid arguments/mode preserve the destination. The exact
 * metadata profile is qualified structurally; its cut is derived from the
 * supplied offsets, never from half the padded table row count. */
lie_status lie_qwen_row_retention_build(const lie_qwen_ngram_options *,
    const lie_row_retention_geometry *, uint32_t context, uint32_t max_chunk,
    const char *architecture, const char *mode, lie_qwen_row_retention_policy *, lie_error *);
lie_row_retention_hint lie_qwen_row_retention_choose(const lie_qwen_row_retention_policy *,
    const lie_qwen_row_retention_scope *, uint32_t begin, size_t count,
    uint32_t registered_sequences);
/* Configure once before any sequence/ticket or reader submission. Copies
 * immutable policy; all request choices remain copied into individual tickets. */
lie_status lie_qwen_preparation_retention_configure(lie_qwen_preparation *,
    const char *architecture, const char *mode, lie_error *);
lie_status lie_qwen_preparation_retention_describe(const lie_qwen_preparation *,
    lie_qwen_row_retention_info *);
/* Actual provider scalar binding. Public/unscoped submit remains native.
 * Scope is copied, not borrowed; lookahead inherits the parent's scope and
 * chooses using its own future validated frontier. Promotion checks scope too. */
lie_status lie_qwen_preparation_submit_scoped(lie_qwen_preparation *,
    const lie_qwen_preparation_sequence *, uint32_t begin, const int32_t *history,
    size_t history_count, const int32_t *tokens, size_t count,
    const lie_qwen_row_retention_scope *, uint64_t *, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
#endif
