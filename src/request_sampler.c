/* SPDX-License-Identifier: MIT */
#include "lie/request_sampler.h"
#include <math.h>
#include <stdlib.h>

struct lie_request_sampler {
  lie_sampling_policy policy;
  lie_sampling_history_storage history;
  lie_dry_state *dry;
  lie_grammar_state *grammar;
  const lie_grammar_program *program;
  const lie_grammar_vocabulary *vocabulary;
  lie_sampling_draw_state draw;
  uint64_t diagnostic_tag;
};
static lie_request_sampler_result ok(void) {
  return (lie_request_sampler_result){LIE_REQUEST_SAMPLER_OK, 0};
}
static lie_request_sampler_result fail(lie_request_sampler_domain domain, int detail) {
  return (lie_request_sampler_result){domain, detail};
}
static lie_request_sampler_result history_result(lie_sampling_history_status rc) {
  return rc == LIE_HISTORY_OK ? ok() : fail(LIE_REQUEST_SAMPLER_HISTORY, rc);
}
static lie_request_sampler_result grammar_result(lie_grammar_status rc) {
  return rc == LIE_GRAMMAR_OK ? ok() : fail(LIE_REQUEST_SAMPLER_GRAMMAR, rc);
}
static lie_request_sampler_result dry_result(lie_dry_status rc) {
  return rc == LIE_DRY_OK ? ok() : fail(LIE_REQUEST_SAMPLER_DRY, rc);
}
static lie_sampling_history_options history_options(const lie_sampling_policy *p) {
  lie_sampling_history_options o;
  lie_sampling_history_options_init(&o);
  o.repeat_last_n = p->repeat_last_n;
  o.generated = p->frequency_penalty != 0 || p->presence_penalty != 0;
  o.repetition = p->repeat_penalty != 1 && p->repeat_last_n != 0;
  return o;
}
static bool valid_ids(const lie_request_sampler *s, const uint32_t *ids, size_t n) {
  if (n && !ids) return false;
  if (s->dry) {
    const uint32_t vocab = lie_dry_vocabulary(s->dry);
    for (size_t i = 0; i < n; ++i) if (ids[i] >= vocab) return false;
  }
  return true;
}
void lie_request_sampler_destroy(lie_request_sampler *s) {
  if (!s) return;
  lie_grammar_state_release(s->grammar);
  lie_dry_destroy(s->dry);
  lie_sampling_history_storage_release(&s->history);
  free(s);
}
lie_request_sampler_result lie_request_sampler_create(
    const lie_sampling_policy *policy, const lie_dry_options *dry_options,
    uint32_t dry_vocabulary, const lie_dry_breaker *breakers, size_t breaker_count,
    const lie_grammar_program *program, const lie_grammar_vocabulary *vocabulary,
    const uint32_t *initial_history, size_t history_count, uint64_t initial_rng,
    lie_request_sampler **out) {
  if (!out || !policy || lie_sampling_policy_validate(policy) != LIE_SAMPLING_POLICY_OK ||
      (program == NULL) != (vocabulary == NULL) ||
      (!initial_history && history_count) || (!dry_options && breaker_count))
    return fail(LIE_REQUEST_SAMPLER_INVALID, 0);
  lie_request_sampler *s = calloc(1, sizeof(*s));
  if (!s) return fail(LIE_REQUEST_SAMPLER_RESOURCE, 0);
  s->policy = *policy; s->program = program; s->vocabulary = vocabulary;
  lie_sampling_draw_init(&s->draw, initial_rng);
  lie_request_sampler_result result = history_result(
      lie_sampling_history_storage_init(&s->history, NULL));
  if (result.domain != LIE_REQUEST_SAMPLER_OK) goto failed;
  if (dry_options) {
    result = dry_result(lie_dry_create(dry_options, dry_vocabulary, breakers,
                                      breaker_count, 32u * 1024u * 1024u, &s->dry));
    if (result.domain != LIE_REQUEST_SAMPLER_OK) goto failed;
  }
  result = lie_request_sampler_reset(s, initial_history, history_count);
  if (result.domain != LIE_REQUEST_SAMPLER_OK) goto failed;
  *out = s;
  return ok();
failed:
  lie_request_sampler_destroy(s);
  return result;
}
lie_request_sampler_result lie_request_sampler_clone(const lie_request_sampler *source,
                                                      lie_request_sampler **out) {
  if (!source || !out) return fail(LIE_REQUEST_SAMPLER_INVALID, 0);
  lie_request_sampler *s = calloc(1, sizeof(*s));
  if (!s) return fail(LIE_REQUEST_SAMPLER_RESOURCE, 0);
  s->policy = source->policy; s->program = source->program;
  s->vocabulary = source->vocabulary; s->draw = source->draw;
  s->diagnostic_tag = source->diagnostic_tag;
  lie_request_sampler_result result = history_result(
      lie_sampling_history_storage_init(&s->history, NULL));
  if (result.domain != LIE_REQUEST_SAMPLER_OK) goto failed;
  result = history_result(lie_sampling_history_storage_clone(&s->history, &source->history));
  if (result.domain != LIE_REQUEST_SAMPLER_OK) goto failed;
  result = dry_result(lie_dry_clone(source->dry, &s->dry));
  if (result.domain != LIE_REQUEST_SAMPLER_OK) goto failed;
  if (source->grammar) {
    result = grammar_result(lie_grammar_state_duplicate(source->grammar, &s->grammar));
    if (result.domain != LIE_REQUEST_SAMPLER_OK) goto failed;
  }
  *out = s;
  return ok();
failed:
  lie_request_sampler_destroy(s);
  return result;
}
lie_request_sampler_result lie_request_sampler_reset(lie_request_sampler *s,
                                                      const uint32_t *tokens, size_t n) {
  if (!s || (n && !tokens)) return fail(LIE_REQUEST_SAMPLER_INVALID, 0);
  lie_grammar_state *next = NULL;
  if (s->program) {
    lie_request_sampler_result result = grammar_result(lie_grammar_start(s->program, &next));
    if (result.domain != LIE_REQUEST_SAMPLER_OK) return result;
  }
  if (!valid_ids(s, tokens, n)) {
    lie_grammar_state_release(next);
    return fail(LIE_REQUEST_SAMPLER_DRY, LIE_DRY_INVALID);
  }
  const lie_sampling_history_options options = history_options(&s->policy);
  lie_request_sampler_result result = history_result(
      lie_sampling_history_storage_reset(&s->history, &options, tokens, n));
  if (result.domain != LIE_REQUEST_SAMPLER_OK) {
    lie_grammar_state_release(next);
    return result;
  }
  /* IDs have been validated, so dry_reset cannot refuse or allocate. */
  (void)lie_dry_reset(s->dry, tokens, n);
  lie_grammar_state_release(s->grammar);
  s->grammar = next;
  lie_sampling_draw_clear_pending(&s->draw);
  return ok();
}
lie_request_sampler_result lie_request_sampler_accept(lie_request_sampler *s,
                                                       const uint32_t *tokens, size_t n) {
  if (!s || (n && !tokens)) return fail(LIE_REQUEST_SAMPLER_INVALID, 0);
  if (!valid_ids(s, tokens, n)) return fail(LIE_REQUEST_SAMPLER_DRY, LIE_DRY_INVALID);
  lie_grammar_state *next = NULL;
  if (s->program && n) {
    lie_request_sampler_result result = grammar_result(
        lie_grammar_state_duplicate(s->grammar, &next));
    if (result.domain != LIE_REQUEST_SAMPLER_OK) return result;
    for (size_t i = 0; i < n; ++i) {
      lie_grammar_state *advanced = NULL;
      result = grammar_result(lie_vocabulary_accept(s->vocabulary, s->program,
                                                     next, tokens[i], &advanced));
      if (result.domain != LIE_REQUEST_SAMPLER_OK) {
        lie_grammar_state_release(next);
        return result;
      }
      lie_grammar_state_release(next);
      next = advanced;
    }
  }
  lie_request_sampler_result result = history_result(
      lie_sampling_history_storage_accept(&s->history, tokens, n));
  if (result.domain != LIE_REQUEST_SAMPLER_OK) {
    lie_grammar_state_release(next);
    return result;
  }
  /* IDs have been validated, so dry_accept cannot refuse or allocate. */
  (void)lie_dry_accept(s->dry, tokens, n);
  if (s->program && n) {
    lie_grammar_state_release(s->grammar);
    s->grammar = next;
  }
  return ok();
}
void lie_request_sampler_clear_constraint(lie_request_sampler *s) {
  if (!s) return;
  lie_grammar_state_release(s->grammar);
  s->grammar = NULL; s->program = NULL; s->vocabulary = NULL;
}
const lie_sampling_policy *lie_request_sampler_policy(const lie_request_sampler *s) {
  return s ? &s->policy : NULL;
}
const lie_sampling_history *lie_request_sampler_history(const lie_request_sampler *s) {
  return s ? &s->history.state : NULL;
}
const lie_grammar_state *lie_request_sampler_grammar(const lie_request_sampler *s) {
  return s ? s->grammar : NULL;
}
lie_dry_state *lie_request_sampler_dry(const lie_request_sampler *s) {
  return s ? s->dry : NULL;
}
lie_sampling_draw_state *lie_request_sampler_draw(lie_request_sampler *s) {
  return s ? &s->draw : NULL;
}
uint64_t lie_request_sampler_diagnostic_tag(const lie_request_sampler *s) {
  return s ? s->diagnostic_tag : 0;
}
bool lie_request_sampler_set_diagnostic_tag(lie_request_sampler *s, uint64_t tag) {
  if (!s) return false;
  s->diagnostic_tag = tag;
  return true;
}
void lie_request_sampler_prepare_report(lie_request_sampler *s) {
  if (s) lie_dry_prepare(s->dry);
}
lie_request_sampler_result lie_request_sampler_report(
    const lie_request_sampler *s, float *row, size_t count,
    const float *bias, size_t bias_count) {
  if (!s || (count && !row) || (bias_count && !bias))
    return fail(LIE_REQUEST_SAMPLER_INVALID, 0);
  const lie_sampling_history *history = &s->history.state;
  const double temperature = s->policy.temperature > 0 ? s->policy.temperature : 1;
  for (size_t i = 0; i < count; ++i) {
    if (!isfinite(row[i])) continue;
    size_t left = 0, right = history->penalty_count;
    while (left < right) {
      const size_t middle = left + (right - left) / 2;
      if (history->penalties[middle].token < i) left = middle + 1;
      else right = middle;
    }
    double value = left == history->penalty_count ||
                   history->penalties[left].token != i
        ? (double)row[i]
        : lie_sampling_penalize(row[i], s->policy.repeat_penalty,
            s->policy.frequency_penalty, s->policy.presence_penalty,
            history->penalties[left].repeated,
            history->penalties[left].generated_count);
    if (s->dry) value = lie_dry_adjust(s->dry, (uint32_t)i, (float)value);
    const double offset = i < bias_count ? bias[i] : 0.0;
    row[i] = (float)((offset + value) / temperature);
  }
  return ok();
}
lie_request_sampler_result lie_request_sampler_sample(
    lie_request_sampler *s, const float *logits, size_t count,
    const float *bias, size_t bias_count,
    const uint8_t *allowed, size_t allowed_count,
    lie_sampling_workspace *workspace, uint32_t *token) {
  if (!s || !logits || !count || count > UINT32_MAX || !token ||
      (bias_count && !bias) || (allowed_count && !allowed))
    return fail(LIE_REQUEST_SAMPLER_INVALID, 0);
  uint32_t pending = 0;
  if (lie_sampling_draw_peek(&s->draw, &pending)) {
    if (pending >= count) return fail(LIE_REQUEST_SAMPLER_PENDING_RANGE, 0);
    if (allowed) {
      if (pending >= allowed_count)
        return fail(LIE_REQUEST_SAMPLER_INVALID, 0);
      if (!allowed[pending])
        return fail(LIE_REQUEST_SAMPLER_PENDING_CONSTRAINT, 0);
    }
    lie_sampling_draw_clear_pending(&s->draw);
    *token = pending;
    return ok();
  }
  if ((allowed && allowed_count != count) || (!allowed && allowed_count))
    return fail(LIE_REQUEST_SAMPLER_INVALID, 0);
  lie_sampling_options options;
  lie_sampling_options_init(&options);
  options.temperature = s->policy.temperature;
  options.top_k = s->policy.top_k;
  options.top_p = s->policy.top_p;
  options.min_p = s->policy.min_p;
  options.min_keep = s->policy.min_keep;
  options.repeat_penalty = s->policy.repeat_penalty;
  options.frequency_penalty = s->policy.frequency_penalty;
  options.presence_penalty = s->policy.presence_penalty;
  const lie_sampling_history *history = &s->history.state;
  const lie_sampling_row row = {
      logits, count, history->penalties, history->penalty_count,
      bias, bias_count, allowed, allowed_count, s->dry};
  if (options.temperature == 0) {
    const lie_sampling_status rc = lie_sampling_greedy(&row, &options, token);
    return rc == LIE_SAMPLING_OK ? ok() : fail(LIE_REQUEST_SAMPLER_SAMPLE, rc);
  }
  if (!workspace) return fail(LIE_REQUEST_SAMPLER_INVALID, 0);
  size_t length = 0;
  lie_sampling_status rc = lie_sampling_build(&row, &options, workspace, &length);
  if (rc != LIE_SAMPLING_OK) return fail(LIE_REQUEST_SAMPLER_SAMPLE, rc);
  rc = lie_sampling_draw(workspace->entries, length, &s->draw.rng, token);
  return rc == LIE_SAMPLING_OK ? ok() : fail(LIE_REQUEST_SAMPLER_SAMPLE, rc);
}
lie_request_sampler_result lie_request_sampler_sample_cycle(
    lie_request_sampler *s, const float *logits, size_t count,
    const float *bias, size_t bias_count,
    lie_request_sampler_mask_leaf mask, void *mask_context,
    lie_sampling_workspace *workspace, uint32_t *token) {
  if (!s || !token) return fail(LIE_REQUEST_SAMPLER_INVALID, 0);
  if (!count) return fail(LIE_REQUEST_SAMPLER_EMPTY_ROW, 0);
  if (count > UINT32_MAX) return fail(LIE_REQUEST_SAMPLER_VOCAB_RANGE, 0);
  if (!logits) return fail(LIE_REQUEST_SAMPLER_INVALID, 0);
  uint32_t pending = 0;
  const bool has_pending = lie_sampling_draw_peek(&s->draw, &pending);
  if (has_pending && pending >= count)
    return fail(LIE_REQUEST_SAMPLER_PENDING_RANGE, 0);
  const uint8_t *allowed = NULL;
  size_t allowed_count = 0;
  if (mask) {
    if (!mask(mask_context, has_pending, pending, &allowed, &allowed_count))
      return fail(LIE_REQUEST_SAMPLER_MASK_LEAF, 0);
    if (!has_pending && allowed_count != count)
      return fail(LIE_REQUEST_SAMPLER_MASK_VOCAB, 0);
  }
  return lie_request_sampler_sample(s, logits, count, bias, bias_count,
      allowed, allowed_count, workspace, token);
}
lie_request_sampler_result lie_request_sampler_compact_cycle(
    const lie_request_sampler *s, const float *logits, size_t count,
    const uint32_t *ids, size_t id_count,
    lie_request_sampler_compact_mask_leaf mask,
    lie_request_sampler_compact_rank_leaf rank, void *context) {
  if (!s || !rank) return fail(LIE_REQUEST_SAMPLER_INVALID, 0);
  const float *prepared = logits;
  if (mask && !mask(context, logits, count, ids, id_count, &prepared))
    return fail(LIE_REQUEST_SAMPLER_MASK_LEAF, 0);
  if (count != id_count) return fail(LIE_REQUEST_SAMPLER_COMPACT_SIZE, 0);
  if (!rank(context, prepared, count, ids, id_count))
    return fail(LIE_REQUEST_SAMPLER_COMPACT_LEAF, 0);
  return ok();
}
lie_request_sampler_result lie_request_sampler_distribution_cycle(
    const lie_request_sampler *s, const float *logits, size_t count,
    lie_request_sampler_distribution_validate_leaf validate,
    lie_request_sampler_distribution_mask_leaf mask,
    lie_request_sampler_distribution_greedy_leaf greedy,
    lie_request_sampler_distribution_rank_leaf rank, void *context) {
  if (!s || !validate || !rank || (mask && !greedy))
    return fail(LIE_REQUEST_SAMPLER_INVALID, 0);
  if (mask && s->policy.temperature == 0) {
    if (!validate(context) || !greedy(context, logits, count))
      return fail(LIE_REQUEST_SAMPLER_DISTRIBUTION_LEAF, 0);
    return ok();
  }
  const float *prepared = logits;
  if (mask) {
    if (!mask(context, logits, count, &prepared))
      return fail(LIE_REQUEST_SAMPLER_DISTRIBUTION_LEAF, 0);
  } else if (!validate(context)) {
    return fail(LIE_REQUEST_SAMPLER_DISTRIBUTION_LEAF, 0);
  }
  if (!rank(context, prepared, count, mask != NULL))
    return fail(LIE_REQUEST_SAMPLER_DISTRIBUTION_LEAF, 0);
  return ok();
}
lie_request_sampler_result lie_request_sampler_verify_proposal(
    lie_request_sampler *s, const lie_sampling_probability *target,
    size_t target_count, size_t vocabulary,
    const lie_sampling_proposal_view *proposal, lie_sampling_workspace *draft,
    lie_sampling_workspace *residual, uint32_t *token, bool *accepted) {
  if (!s) return fail(LIE_REQUEST_SAMPLER_INVALID, 0);
  const lie_sampling_status rc = lie_sampling_proposal_verify(
      target, target_count, vocabulary, proposal, draft, residual,
      &s->draw.rng, token, accepted);
  return rc == LIE_SAMPLING_OK ? ok() : fail(LIE_REQUEST_SAMPLER_SAMPLE, rc);
}
lie_request_sampler_result lie_request_sampler_draft_cycle(
    uint64_t *rng, uint32_t draft, lie_request_draft_sample_leaf sample,
    lie_request_draft_stop_leaf stop, lie_request_draft_accept_leaf accept,
    lie_request_draft_restore_leaf restore, void *context,
    lie_request_draft_decision *decision) {
  if (!rng || !sample || !stop || !accept || !restore || !decision)
    return fail(LIE_REQUEST_SAMPLER_INVALID, 0);
  const uint64_t before = *rng;
  uint32_t token = 0;
  if (!sample(context, &token))
    return fail(LIE_REQUEST_SAMPLER_DRAFT_LEAF, 0);
  bool stopped = false;
  if (!stop(context, token, &stopped))
    return fail(LIE_REQUEST_SAMPLER_DRAFT_LEAF, 0);
  if (stopped) {
    *decision = LIE_REQUEST_DRAFT_STOP;
    return ok();
  }
  if (token != draft) {
    restore(context, before);
    *decision = LIE_REQUEST_DRAFT_REJECT;
    return ok();
  }
  if (!accept(context, token))
    return fail(LIE_REQUEST_SAMPLER_DRAFT_LEAF, 0);
  *decision = LIE_REQUEST_DRAFT_ACCEPT;
  return ok();
}
lie_request_sampler_result lie_request_sampler_mtp_candidates(
    size_t count, size_t capacity) {
  return count && count <= capacity ? ok()
      : fail(LIE_REQUEST_SAMPLER_MTP_CANDIDATES, 0);
}
lie_request_sampler_result lie_request_sampler_mtp_envelope(
    size_t count, size_t capacity, uint32_t token, size_t vocabulary,
    float probability) {
  if (!count || count > capacity || token >= vocabulary ||
      !isfinite(probability) || probability <= 0 || probability > 1)
    return fail(LIE_REQUEST_SAMPLER_MTP_ENVELOPE, 0);
  return ok();
}
