/* SPDX-License-Identifier: MIT */
/* Owner-only numerical diagnostics; no HTTP, scheduler or sampling policy. */
#ifndef LIE_SAMPLING_OBSERVER_H
#define LIE_SAMPLING_OBSERVER_H
#include "lie/mtp.h"
#include "lie/sampling.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_SAMPLING_OBSERVER_ABI 1u
typedef enum {
  LIE_SAMPLING_OBSERVE_TARGET_DRAW = 1,
  LIE_SAMPLING_OBSERVE_PROPOSAL = 2,
  LIE_SAMPLING_OBSERVE_VERIFICATION = 3
} lie_sampling_observation_kind;
typedef struct {
  uint32_t abi_version, struct_bytes;
  lie_sampling_observation_kind kind;
  uint32_t token, accepted, deferred;
  uint64_t rng_before, rng_after;
  const float *logits;
  size_t logit_count;
  /* Proposal rows map compact positions to model IDs; target rows use NULL. */
  const uint32_t *logit_ids;
  const uint8_t *allowed;
  size_t allowed_count;
  const uint32_t *history;
  size_t history_count;
  const lie_sampling_penalty *penalties;
  size_t penalty_count;
  const uint32_t *proposal_ids;
  const float *proposal_probabilities;
  size_t proposal_count;
  uint32_t proposal_token;
  float proposal_probability;
} lie_sampling_observation;
typedef struct {
  uint32_t abi_version, struct_bytes;
  void (*observe)(void *, const lie_sampling_observation *);
  void *context;
} lie_sampling_observer;
/* Synchronous single-sequence diagnostic call on the existing device owner.
 * The callback configuration is copied for this call. Its context must outlive
 * the call. All row/mask/history/proposal pointers are borrowed for the callback only.
 * Copy required data there; never retain pointers, throw, destroy state or call
 * executor APIs from the callback. It cannot veto, edit or retry numerical work.
 * A writer failure is recorded by the client and checked after the call returns.
 * No callback is installed after return, including failure. Unsupported providers
 * explicitly refuse. Invalid observer/owner/nested admission preserves output.
 * GPU greedy verification need not expose host rows: absent observations are
 * not evidence for those predictions. No throughput claim includes capture I/O.
 */
lie_status lie_sequence_decode_mtp_observed(lie_sequence *, uint32_t,
    const lie_sampling_observer *, lie_mtp_outcome *, lie_error *);

#define LIE_SAMPLING_SCOPE_ABI 2u
/* Actual sampler controls; immutable pointers remain valid only in observe.
 * No request text, upstream object or mutable policy loan is exposed. */
typedef struct {
  uint32_t abi_version, struct_bytes;
  lie_sampling_policy policy;
  const lie_dry_options *dry;
  const lie_dry_breaker *breakers;
  size_t breaker_count;
  const float *logit_bias;
  size_t logit_bias_count;
  /* Independent of repeat/frequency history: the actual effective DRY ring. */
  lie_dry_history_view dry_history;
} lie_sampling_scope_controls;
/* Passive observation around an existing owner operation. Rows identify the
 * input sequence order, including proposal samplers cloned from those roots.
 * No upstream types cross this boundary. SIZE_MAX identifies an event whose
 * source could not be associated; missed callbacks always invalidate capture.
 * All callbacks are nonthrowing, cannot enter executor APIs and borrow their
 * arguments only until return. They cannot edit/veto/retry inference. */
typedef struct {
  uint32_t abi_version, struct_bytes;
  void (*observe)(void *, size_t row, const lie_sampling_observation *,
                   const lie_sampling_scope_controls *);
  void (*missed)(void *, size_t row, lie_status);
  void *context;
} lie_sampling_scope_observer;
typedef struct {
  uint32_t abi_version, struct_bytes;
  uint64_t observed_events, missed_events;
  uint32_t capture_failed, rows;
} lie_sampling_scope_info;
typedef lie_status (*lie_sampling_observed_operation)(void *, lie_error *);
/* The operation executes exactly once after complete scope/owner validation.
 * It retains ordinary AR/MTP/batch dispatch and its own result/error storage.
 * It may call the normal sequence APIs for these rows but must not destroy
 * them or install another observer. Callback/capture failures are reported in
 * info and do not change its return value or numerical decisions. Invalid or
 * unsupported admission does not execute the operation and preserves info.
 * This function installs no observer after return, including operation failure.
 * Captured timings include observer overhead and are not throughput evidence. */
lie_status lie_sequences_sampling_observed(lie_sequence *const *, size_t,
    const lie_sampling_scope_observer *, lie_sampling_observed_operation,
    void *operation_context, lie_sampling_scope_info *, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
