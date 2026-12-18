/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_MTP_LENGTH_H
#define LIE_QWEN_MTP_LENGTH_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "lie/qwen_mtp_policy.h"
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
    lie_qwen_mtp_policy policy;
    lie_qwen_mtp_length_state state;
    uint8_t retry_period; /* Runtime C1 vector experiment; default 16. */
    bool exact_serial_verifier; /* Runtime policy, not part of the snapshot. */
    bool ds4_cycle_enabled; /* Runtime-only Qwen cycle policy. */
    bool ds4_seeded;
    bool ds4_pending_valid;
    int32_t ds4_pending_parent;
    uint32_t ds4_pending_position;
    bool ds4_depth3_engaged;
    uint8_t ds4_forced_depth; /* 0=auto, 2/3=diagnostic row depth. */
    uint8_t ds4_first_accept_window;
    bool batch_seeded; /* A decode committed after the latest prompt/reset. */
    uint32_t ds4_cycles;
    uint32_t ds4_reject2_streak;
} lie_qwen_mtp_length;

void lie_qwen_mtp_length_init(lie_qwen_mtp_length *, uint32_t limit,
    uint32_t concurrency);
void lie_qwen_mtp_length_reset(lie_qwen_mtp_length *);
/* Diagnostic only. Native C1 vector mode accepts 0..16; other routes keep
 * their original retry policy. Serialized estimator layout is unchanged. */
bool lie_qwen_mtp_length_set_retry_period(lie_qwen_mtp_length *, uint32_t tokens);
void lie_qwen_mtp_length_set_exact_serial(lie_qwen_mtp_length *, bool enabled);
void lie_qwen_mtp_length_set_ds4_cycle(lie_qwen_mtp_length *, bool enabled);
/* Enter the single-row cycle after a committed greedy C8 verification.
 * Only the ability to propose survives. Rebuild the head from kept rows. */
void lie_qwen_mtp_length_enter_from_batch(lie_qwen_mtp_length *,
    uint32_t hidden_base, size_t tokens, uint32_t predictor);
/* With a tagged vocabulary the next serial step can project from the
 * saved predictor hidden state. An untagged proposal cannot be deferred.
 * The grant bounds this step and may grow again on the next step. */
bool lie_qwen_mtp_length_defer_head(const lie_qwen_mtp_length *, bool tagged,
    bool speculative, size_t emitted, size_t grant);
void lie_qwen_mtp_length_set_ds4_depth(lie_qwen_mtp_length *, uint8_t depth);
/* A changed prompt invalidates the pending predictor proposal. Keep the
 * measured depth window, as DS4 does, but require one ordinary target row. */
void lie_qwen_mtp_length_invalidate_ds4_draft(lie_qwen_mtp_length *);
/* Candidate batch verification starts after an ordinary decode establishes
 * the frontier. Switching between isolated and batched policy preserves it. */
bool lie_qwen_mtp_length_batch_seeded(const lie_qwen_mtp_length *);
/* Preserve the original outcome slots. Only split a mixed cohort if at
 * least two independent sessions can share the next verification pass. */
typedef struct {
    uint8_t ready[8], initial[8];
    size_t ready_count, initial_count;
} lie_qwen_mtp_seed_groups;
bool lie_qwen_mtp_split_seeds(const lie_qwen_mtp_length *const *rows,
    size_t count, lie_qwen_mtp_seed_groups *groups);
/* Select a second draft for one row of the exact greedy C8 target. The
 * caller owns cohort eligibility and remaining proposal capacity. */
bool lie_qwen_mtp_length_batch_second_draft(const lie_qwen_mtp_length *);
typedef struct {
    const lie_qwen_mtp_length *length;
    size_t max_tokens;
} lie_qwen_mtp_batch_depth_row;
/* One bit per eligible row of the exact greedy C8 target. The optional
 * cohort gate requires six eligible rows before adding a second draft. */
uint32_t lie_qwen_mtp_length_batch_second_draft_mask(
    const lie_qwen_mtp_batch_depth_row *, size_t count, bool cohort_gate);
void lie_qwen_mtp_length_set_ds4_pending(lie_qwen_mtp_length *,
    uint32_t position, int32_t parent);
bool lie_qwen_mtp_length_get_ds4_pending(const lie_qwen_mtp_length *,
    uint32_t position, int32_t *parent);
void lie_qwen_mtp_length_clear_ds4_pending(lie_qwen_mtp_length *);
/* Tagged runtime state in the existing snapshot header's reserved word. Zero
 * remains the old format, which starts with an ordinary target cycle. */
uint32_t lie_qwen_mtp_length_export_ds4_state(const lie_qwen_mtp_length *);
bool lie_qwen_mtp_length_import_ds4_state(lie_qwen_mtp_length *,uint32_t);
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
