/* SPDX-License-Identifier: MIT */
/* Request-owned sampling state; numerical logits and immutable loans stay outside. */
#ifndef LIE_REQUEST_SAMPLER_H
#define LIE_REQUEST_SAMPLER_H
#include "lie/sampling.h"
#include "lie/sampling_distribution.h"
#include "lie/sampling_storage.h"
#include "lie/grammar_vocabulary.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_REQUEST_SAMPLER_ABI 1u
typedef struct lie_request_sampler lie_request_sampler;
typedef enum {
  LIE_REQUEST_SAMPLER_OK,
  LIE_REQUEST_SAMPLER_INVALID,
  LIE_REQUEST_SAMPLER_HISTORY,
  LIE_REQUEST_SAMPLER_DRY,
  LIE_REQUEST_SAMPLER_GRAMMAR,
  LIE_REQUEST_SAMPLER_RESOURCE,
  LIE_REQUEST_SAMPLER_SAMPLE,
  LIE_REQUEST_SAMPLER_PENDING_RANGE,
  LIE_REQUEST_SAMPLER_PENDING_CONSTRAINT,
  LIE_REQUEST_SAMPLER_EMPTY_ROW,
  LIE_REQUEST_SAMPLER_VOCAB_RANGE,
  LIE_REQUEST_SAMPLER_MASK_VOCAB,
  LIE_REQUEST_SAMPLER_MASK_LEAF,
  LIE_REQUEST_SAMPLER_COMPACT_SIZE,
  LIE_REQUEST_SAMPLER_COMPACT_LEAF,
  LIE_REQUEST_SAMPLER_DISTRIBUTION_LEAF,
  LIE_REQUEST_SAMPLER_DRAFT_LEAF,
  LIE_REQUEST_SAMPLER_MTP_CANDIDATES,
  LIE_REQUEST_SAMPLER_MTP_ENVELOPE
} lie_request_sampler_domain;
typedef struct {
  lie_request_sampler_domain domain;
  /* Native status of the failing subsystem, or zero for INVALID/RESOURCE. */
  int detail;
} lie_request_sampler_result;
/* Program and vocabulary are borrowed immutable loans and must outlive every
 * clone. They must be supplied together. Dry breakers are copied by dry_create.
 * initial_rng is the caller's already-resolved seed, including random-seed
 * handling. Body, history, grammar and DRY are owned by the returned state.
 * No device, model, scheduler or global cache is accessed. Caller serializes. */
lie_request_sampler_result lie_request_sampler_create(
    const lie_sampling_policy *, const lie_dry_options *, uint32_t dry_vocabulary,
    const lie_dry_breaker *, size_t breaker_count,
    const lie_grammar_program *, const lie_grammar_vocabulary *,
    const uint32_t *initial_history, size_t history_count,
    uint64_t initial_rng, lie_request_sampler **);
lie_request_sampler_result lie_request_sampler_clone(
    const lie_request_sampler *, lie_request_sampler **);
void lie_request_sampler_destroy(lie_request_sampler *);
/* Reset and accept publish grammar/history/DRY together. Refusal preserves
 * logical request state; history allocation diagnostics may grow on refusal.
 * Reset clears a deferred token but preserves RNG. Accept changes neither. */
lie_request_sampler_result lie_request_sampler_reset(
    lie_request_sampler *, const uint32_t *, size_t);
lie_request_sampler_result lie_request_sampler_accept(
    lie_request_sampler *, const uint32_t *, size_t);
/* For speculative draft q: clone, then remove its grammar loan and snapshot.
 * Target p keeps its independent original state. */
void lie_request_sampler_clear_constraint(lie_request_sampler *);
const lie_sampling_policy *lie_request_sampler_policy(const lie_request_sampler *);
const lie_sampling_history *lie_request_sampler_history(const lie_request_sampler *);
const lie_grammar_state *lie_request_sampler_grammar(const lie_request_sampler *);
lie_dry_state *lie_request_sampler_dry(const lie_request_sampler *);
lie_sampling_draw_state *lie_request_sampler_draw(lie_request_sampler *);
/* Owner-only diagnostic correlation, never sampling policy or an address.
 * Clones inherit the value; reset/accept preserve it. A scope restores the
 * root's previous value on exit. Expired integer tags carry no borrowed data. */
uint64_t lie_request_sampler_diagnostic_tag(const lie_request_sampler *);
bool lie_request_sampler_set_diagnostic_tag(lie_request_sampler *, uint64_t);
/* Reporting keeps the provider's mask lookup before adjustment. Call prepare
 * before that lookup to preserve DRY preparation/error order, then transform
 * the caller-owned masked row in place. Bias is an immutable borrowed loan. */
void lie_request_sampler_prepare_report(lie_request_sampler *);
lie_request_sampler_result lie_request_sampler_report(
    const lie_request_sampler *, float *row, size_t count,
    const float *bias, size_t bias_count);
/* Select one token from a borrowed full-vocabulary row. The caller supplies
 * immutable bias/mask loans and a temporary workspace; none are retained.
 * The pending token is checked and consumed before numerical work. Failure
 * leaves the RNG and pending token unchanged; workspace and DRY caches may be
 * modified while building a distribution. A singleton consumes no RNG draw. */
lie_request_sampler_result lie_request_sampler_sample(
    lie_request_sampler *, const float *logits, size_t count,
    const float *bias, size_t bias_count,
    const uint8_t *allowed, size_t allowed_count,
    lie_sampling_workspace *, uint32_t *token);
/* Complete selected full-row decision order. The immutable grammar mask is
 * borrowed from one nonthrowing provider callback only after row and pending
 * range checks. For a pending token the callback also performs its original
 * checked mask lookup before C17 consumes the deferred draw. The returned
 * mask remains readable until this call returns. A failed callback preserves
 * the draw state; the provider projects its retained exception afterward. */
typedef bool (*lie_request_sampler_mask_leaf)(void *, bool has_pending,
    uint32_t pending_token, const uint8_t **allowed, size_t *allowed_count);
lie_request_sampler_result lie_request_sampler_sample_cycle(
    lie_request_sampler *, const float *logits, size_t count,
    const float *bias, size_t bias_count,
    lie_request_sampler_mask_leaf, void *mask_context,
    lie_sampling_workspace *, uint32_t *token);
/* Selected compact distribution order. A provider mask leaf may replace the
 * borrowed row before the size check, matching the constrained path. The
 * rank leaf owns the unchanged numerical implementation and its exception;
 * neither callback nor row is retained and the request RNG is untouched. */
typedef bool (*lie_request_sampler_compact_mask_leaf)(void *,
    const float *logits, size_t count, const uint32_t *ids, size_t id_count,
    const float **prepared);
typedef bool (*lie_request_sampler_compact_rank_leaf)(void *,
    const float *prepared, size_t count, const uint32_t *ids, size_t id_count);
lie_request_sampler_result lie_request_sampler_compact_cycle(
    const lie_request_sampler *, const float *logits, size_t count,
    const uint32_t *ids, size_t id_count,
    lie_request_sampler_compact_mask_leaf,
    lie_request_sampler_compact_rank_leaf, void *context);
/* Selected dense Distribution order, including the constrained greedy
 * singleton. Leaves preserve provider validation/mask/numerical behavior and
 * may report exceptions without crossing the C ABI. The C17 request policy
 * selects their sequence; no draw or request state mutation occurs here. */
typedef bool (*lie_request_sampler_distribution_validate_leaf)(void *);
typedef bool (*lie_request_sampler_distribution_mask_leaf)(void *,
    const float *logits, size_t count, const float **prepared);
typedef bool (*lie_request_sampler_distribution_greedy_leaf)(void *,
    const float *logits, size_t count);
typedef bool (*lie_request_sampler_distribution_rank_leaf)(void *,
    const float *prepared, size_t count, bool was_masked);
lie_request_sampler_result lie_request_sampler_distribution_cycle(
    const lie_request_sampler *, const float *logits, size_t count,
    lie_request_sampler_distribution_validate_leaf,
    lie_request_sampler_distribution_mask_leaf,
    lie_request_sampler_distribution_greedy_leaf,
    lie_request_sampler_distribution_rank_leaf, void *context);
/* Verify a prevalidated MTP proposal against a borrowed target distribution.
 * The request owner supplies its RNG to the existing C17 numerical verifier.
 * On refusal the underlying verifier preserves RNG, token and acceptance. */
lie_request_sampler_result lie_request_sampler_verify_proposal(
    lie_request_sampler *, const lie_sampling_probability *target,
    size_t target_count, size_t vocabulary,
    const lie_sampling_proposal_view *, lie_sampling_workspace *draft,
    lie_sampling_workspace *residual, uint32_t *token, bool *accepted);
/* Deterministic MTP draft verification. rng is the borrowed RNG word of the
 * C17 request owner. The original order is sample, stop observation, draft
 * comparison, then accept. Only a mismatch invokes the original restore
 * leaf, which restores RNG and clears any deferred token. Callback failure
 * and a stop retain the state left by the callback. */
typedef enum {
  LIE_REQUEST_DRAFT_ACCEPT,
  LIE_REQUEST_DRAFT_REJECT,
  LIE_REQUEST_DRAFT_STOP
} lie_request_draft_decision;
typedef bool (*lie_request_draft_sample_leaf)(void *, uint32_t *token);
typedef bool (*lie_request_draft_stop_leaf)(void *, uint32_t token, bool *stop);
typedef bool (*lie_request_draft_accept_leaf)(void *, uint32_t token);
typedef void (*lie_request_draft_restore_leaf)(void *, uint64_t rng);
lie_request_sampler_result lie_request_sampler_draft_cycle(
    uint64_t *rng, uint32_t draft, lie_request_draft_sample_leaf,
    lie_request_draft_stop_leaf, lie_request_draft_accept_leaf,
    lie_request_draft_restore_leaf,
    void *context, lie_request_draft_decision *decision);
/* Validate reached MTP entry guards before a provider creates spans or
 * distributions. Capacity is supplied by the model; no model-specific limit
 * is stored in the common request owner. The deeper exact-mass check remains
 * lie_sampling_proposal_validate and precedes target distribution creation. */
lie_request_sampler_result lie_request_sampler_mtp_candidates(
    size_t count, size_t capacity);
lie_request_sampler_result lie_request_sampler_mtp_envelope(
    size_t count, size_t capacity, uint32_t token, size_t vocabulary,
    float probability);
#ifdef __cplusplus
}
#endif
#endif
