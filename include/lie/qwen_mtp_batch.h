/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_MTP_BATCH_H
#define LIE_QWEN_MTP_BATCH_H
#include <stddef.h>
#include <stdint.h>
#include "lie/qwen_mtp_policy.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Original Flash-Next physical-batch draft policy. The per-session acceptance
 * estimator supplies expected_tokens; this C17 owner retains measured physical
 * batch costs and chooses a common width. A zero-initialized owner is ready. */
typedef struct {
    float milliseconds[8];
    unsigned samples[8];
    uint64_t cycles;
    uint32_t last_drafts;
} lie_qwen_mtp_batch_cell;
typedef struct {
    lie_qwen_mtp_batch_cell cells[8][8];
    size_t last_concurrency;
    unsigned last_context_bin;
    unsigned stable_cycles;
    lie_qwen_mtp_policy policy;
} lie_qwen_mtp_batch;
typedef struct {
    const void *acceptance; /* Borrowed per-session estimator. */
    uint32_t budget;
    uint32_t probe_depth;
} lie_qwen_mtp_batch_row;

uint32_t lie_qwen_mtp_batch_choose(const lie_qwen_mtp_batch *,
    const lie_qwen_mtp_batch_row *, size_t count, uint32_t context,
    float (*expected_tokens)(const void *, uint32_t));
void lie_qwen_mtp_batch_observe(lie_qwen_mtp_batch *, size_t concurrency,
    uint32_t context, uint32_t drafts, float milliseconds);
/* Copied-token cycles and their following catch-up do not measure a neural
 * width's steady cost. Keep the estimates but reset the consecutive cohort. */
void lie_qwen_mtp_batch_skip_cycle(lie_qwen_mtp_batch *);

#ifdef __cplusplus
}
#endif
#endif
