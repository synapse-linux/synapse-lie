/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_MTP_LENGTH_H
#define LIE_QWEN_MTP_LENGTH_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_QWEN_MTP_MAX_DRAFT_TOKENS 7u

/* Serialized state is the original seven-pair float history followed by five
 * u32 fields. Preserve this exact layout for the existing session snapshots. */
typedef struct {
    float successes[LIE_QWEN_MTP_MAX_DRAFT_TOKENS];
    float failures[LIE_QWEN_MTP_MAX_DRAFT_TOKENS];
    uint32_t retry_tokens, probe_depth, explored_depth, probe_delay;
    uint32_t failed_depths;
} lie_qwen_mtp_length_state;
typedef struct {
    uint32_t limit, concurrency;
    lie_qwen_mtp_length_state state;
} lie_qwen_mtp_length;

void lie_qwen_mtp_length_init(lie_qwen_mtp_length *, uint32_t limit,
    uint32_t concurrency);
void lie_qwen_mtp_length_reset(lie_qwen_mtp_length *);
uint32_t lie_qwen_mtp_length_choose(const lie_qwen_mtp_length *,
    uint32_t budget, uint32_t context);
float lie_qwen_mtp_length_expected(const lie_qwen_mtp_length *,uint32_t drafts);
void lie_qwen_mtp_length_observe(lie_qwen_mtp_length *,size_t accepted,
    size_t drafted,uint32_t context);
void lie_qwen_mtp_length_observe_ar_token(lie_qwen_mtp_length *);
bool lie_qwen_mtp_length_restore(lie_qwen_mtp_length *,
    const lie_qwen_mtp_length_state *);

#ifdef __cplusplus
}
#endif
#endif
