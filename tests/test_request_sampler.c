/* SPDX-License-Identifier: MIT */
/* Synthetic host state transitions. No model inference or GPU evidence. */
#include "lie/request_sampler.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

typedef struct {
  const uint8_t *mask;
  size_t count, calls;
  bool fail, pending;
  uint32_t token;
} sample_mask_fixture;
static void diagnostic_correlation(void) {
  lie_sampling_policy policy;
  lie_sampling_policy_init(&policy);
  lie_request_sampler *root = NULL, *copy = NULL;
  const uint32_t prefix[] = {1, 2, 1};
  assert(!lie_request_sampler_diagnostic_tag(NULL));
  assert(!lie_request_sampler_set_diagnostic_tag(NULL, 42));
  assert(lie_request_sampler_create(&policy, NULL, 0, NULL, 0, NULL, NULL,
      prefix, 3, 123, &root).domain == LIE_REQUEST_SAMPLER_OK);
  assert(!lie_request_sampler_diagnostic_tag(root));
  const lie_sampling_draw_state before = *lie_request_sampler_draw(root);
  assert(lie_request_sampler_set_diagnostic_tag(root, UINT64_MAX));
  assert(lie_request_sampler_clone(root, &copy).domain == LIE_REQUEST_SAMPLER_OK);
  assert(lie_request_sampler_diagnostic_tag(copy) == UINT64_MAX);
  assert(lie_request_sampler_reset(root, prefix, 3).domain == LIE_REQUEST_SAMPLER_OK);
  assert(lie_request_sampler_accept(root, prefix, 3).domain == LIE_REQUEST_SAMPLER_OK);
  lie_request_sampler_clear_constraint(root);
  assert(lie_request_sampler_diagnostic_tag(root) == UINT64_MAX);
  assert(lie_request_sampler_draw(root)->rng == before.rng &&
         lie_request_sampler_draw(root)->has_pending == before.has_pending);
  assert(lie_request_sampler_set_diagnostic_tag(root, 0));
  assert(!lie_request_sampler_diagnostic_tag(root));
  assert(lie_request_sampler_diagnostic_tag(copy) == UINT64_MAX);
  lie_request_sampler_destroy(root);
  assert(lie_request_sampler_diagnostic_tag(copy) == UINT64_MAX);
  lie_request_sampler_destroy(copy);
}
static bool sample_mask(void *context, bool pending, uint32_t token,
                        const uint8_t **mask, size_t *count) {
  sample_mask_fixture *f = context;
  ++f->calls; f->pending = pending; f->token = token;
  if (f->fail) return false;
  *mask = f->mask; *count = f->count;
  return true;
}
typedef struct {
  const float *prepared;
  size_t mask_calls, rank_calls;
  bool fail_mask, fail_rank;
  float seen_first;
} compact_fixture;
static bool compact_mask(void *context, const float *row, size_t count,
                         const uint32_t *ids, size_t id_count,
                         const float **prepared) {
  compact_fixture *f = context;
  ++f->mask_calls;
  (void)row; (void)count; (void)ids; (void)id_count;
  if (f->fail_mask) return false;
  *prepared = f->prepared;
  return true;
}
static bool compact_rank(void *context, const float *row, size_t count,
                         const uint32_t *ids, size_t id_count) {
  compact_fixture *f = context;
  ++f->rank_calls;
  assert(count == id_count && ids);
  f->seen_first = row[0];
  return !f->fail_rank;
}
typedef struct {
  char events[5];
  size_t length;
  const float *masked;
  char fail_event;
  bool was_masked;
  float seen_first;
} distribution_fixture;
static void distribution_event(distribution_fixture *f, char event) {
  assert(f->length < sizeof(f->events) - 1);
  f->events[f->length++] = event;
  f->events[f->length] = '\0';
}
static bool distribution_validate(void *context) {
  distribution_fixture *f = context;
  distribution_event(f, 'V');
  return f->fail_event != 'V';
}
static bool distribution_mask(void *context, const float *row, size_t count,
                              const float **prepared) {
  distribution_fixture *f = context;
  distribution_event(f, 'M');
  assert(row && count == 2);
  *prepared = f->masked;
  return f->fail_event != 'M';
}
static bool distribution_greedy(void *context, const float *row, size_t count) {
  distribution_fixture *f = context;
  distribution_event(f, 'G');
  assert(row && count == 2);
  return f->fail_event != 'G';
}
static bool distribution_rank(void *context, const float *row, size_t count,
                              bool was_masked) {
  distribution_fixture *f = context;
  distribution_event(f, 'R');
  assert(row && count == 2);
  f->was_masked = was_masked;
  f->seen_first = row[0];
  return f->fail_event != 'R';
}
static void distribution_cycle_cases(void) {
  lie_sampling_policy policy;
  lie_sampling_policy_init(&policy);
  policy.temperature = 0;
  lie_request_sampler *state = NULL;
  assert(lie_request_sampler_create(&policy, NULL, 0, NULL, 0,
      NULL, NULL, NULL, 0, 93, &state).domain == LIE_REQUEST_SAMPLER_OK);
  const float row[] = {3, 1}, masked[] = {8, -INFINITY};
  distribution_fixture f = {.masked = masked};
  assert(lie_request_sampler_distribution_cycle(state, row, 2,
      distribution_validate, distribution_mask, distribution_greedy,
      distribution_rank, &f).domain == LIE_REQUEST_SAMPLER_OK);
  assert(f.length == 2 && f.events[0] == 'V' && f.events[1] == 'G');
  f.length = 0; f.fail_event = 'V';
  assert(lie_request_sampler_distribution_cycle(state, row, 2,
      distribution_validate, distribution_mask, distribution_greedy,
      distribution_rank, &f).domain == LIE_REQUEST_SAMPLER_DISTRIBUTION_LEAF);
  assert(f.length == 1 && f.events[0] == 'V');
  lie_request_sampler_destroy(state);
  policy.temperature = 1;
  assert(lie_request_sampler_create(&policy, NULL, 0, NULL, 0,
      NULL, NULL, NULL, 0, 93, &state).domain == LIE_REQUEST_SAMPLER_OK);
  f.length = 0; f.fail_event = 0;
  assert(lie_request_sampler_distribution_cycle(state, row, 2,
      distribution_validate, distribution_mask, distribution_greedy,
      distribution_rank, &f).domain == LIE_REQUEST_SAMPLER_OK);
  assert(f.length == 2 && f.events[0] == 'M' && f.events[1] == 'R' &&
      f.was_masked && f.seen_first == 8);
  f.length = 0; f.fail_event = 'M';
  assert(lie_request_sampler_distribution_cycle(state, row, 2,
      distribution_validate, distribution_mask, distribution_greedy,
      distribution_rank, &f).domain == LIE_REQUEST_SAMPLER_DISTRIBUTION_LEAF);
  assert(f.length == 1 && f.events[0] == 'M');
  f.length = 0; f.fail_event = 'R';
  assert(lie_request_sampler_distribution_cycle(state, row, 2,
      distribution_validate, distribution_mask, distribution_greedy,
      distribution_rank, &f).domain == LIE_REQUEST_SAMPLER_DISTRIBUTION_LEAF);
  assert(f.length == 2 && f.events[0] == 'M' && f.events[1] == 'R');
  f.length = 0;
  f.fail_event = 0;
  assert(lie_request_sampler_distribution_cycle(state, row, 2,
      distribution_validate, NULL, NULL,
      distribution_rank, &f).domain == LIE_REQUEST_SAMPLER_OK);
  assert(f.length == 2 && f.events[0] == 'V' && f.events[1] == 'R' &&
      !f.was_masked && f.seen_first == 3 &&
      lie_request_sampler_draw(state)->rng == 93);
  lie_request_sampler_destroy(state);
}
typedef struct {
  uint64_t *rng;
  uint32_t sampled;
  bool stopped;
  char fail_event;
  char events[5];
  size_t length;
  uint32_t accepted;
  bool pending, restored;
} draft_fixture;
static void draft_event(draft_fixture *f, char event) {
  assert(f->length < sizeof(f->events) - 1);
  f->events[f->length++] = event;
  f->events[f->length] = '\0';
}
static bool draft_sample(void *context, uint32_t *token) {
  draft_fixture *f = context;
  draft_event(f, 'S');
  *f->rng += 7;
  *token = f->sampled;
  return f->fail_event != 'S';
}
static bool draft_stop(void *context, uint32_t token, bool *stopped) {
  draft_fixture *f = context;
  draft_event(f, 'T');
  assert(token == f->sampled);
  *stopped = f->stopped;
  return f->fail_event != 'T';
}
static bool draft_accept(void *context, uint32_t token) {
  draft_fixture *f = context;
  draft_event(f, 'A');
  f->accepted = token;
  return f->fail_event != 'A';
}
static void draft_restore(void *context, uint64_t rng) {
  draft_fixture *f = context;
  draft_event(f, 'R');
  *f->rng = rng;
  f->pending = false;
  f->restored = true;
}
static void draft_cycle_cases(void) {
  uint64_t rng = 93;
  draft_fixture f = {.rng = &rng, .sampled = 2, .pending = true};
  lie_request_draft_decision decision = LIE_REQUEST_DRAFT_STOP;
  assert(lie_request_sampler_draft_cycle(&rng, 3, draft_sample,
      draft_stop, draft_accept, draft_restore, &f, &decision).domain ==
      LIE_REQUEST_SAMPLER_OK);
  assert(decision == LIE_REQUEST_DRAFT_REJECT && rng == 93 &&
      f.restored && !f.pending && f.length == 3 &&
      f.events[0] == 'S' && f.events[1] == 'T' && f.events[2] == 'R');
  f.length = 0; f.stopped = true; f.restored = false;
  assert(lie_request_sampler_draft_cycle(&rng, 3, draft_sample,
      draft_stop, draft_accept, draft_restore, &f, &decision).domain ==
      LIE_REQUEST_SAMPLER_OK);
  assert(decision == LIE_REQUEST_DRAFT_STOP && rng == 100 && !f.restored &&
      f.length == 2 && f.events[0] == 'S' && f.events[1] == 'T');
  f.length = 0; f.stopped = false;
  assert(lie_request_sampler_draft_cycle(&rng, 2, draft_sample,
      draft_stop, draft_accept, draft_restore, &f, &decision).domain ==
      LIE_REQUEST_SAMPLER_OK);
  assert(decision == LIE_REQUEST_DRAFT_ACCEPT && rng == 107 &&
      f.accepted == 2 && f.length == 3 && f.events[0] == 'S' &&
      f.events[1] == 'T' && f.events[2] == 'A');
  f.length = 0; f.fail_event = 'S';
  assert(lie_request_sampler_draft_cycle(&rng, 2, draft_sample,
      draft_stop, draft_accept, draft_restore, &f, &decision).domain ==
      LIE_REQUEST_SAMPLER_DRAFT_LEAF);
  assert(rng == 114 && f.length == 1 && f.events[0] == 'S');
  f.length = 0; f.fail_event = 'T';
  assert(lie_request_sampler_draft_cycle(&rng, 2, draft_sample,
      draft_stop, draft_accept, draft_restore, &f, &decision).domain ==
      LIE_REQUEST_SAMPLER_DRAFT_LEAF);
  assert(rng == 121 && f.length == 2 && f.events[1] == 'T');
  f.length = 0; f.fail_event = 'A';
  assert(lie_request_sampler_draft_cycle(&rng, 2, draft_sample,
      draft_stop, draft_accept, draft_restore, &f, &decision).domain ==
      LIE_REQUEST_SAMPLER_DRAFT_LEAF);
  assert(rng == 128 && f.length == 3 && f.events[2] == 'A');
}
static void mtp_entry_cases(void) {
  assert(lie_request_sampler_mtp_candidates(0, 64).domain ==
      LIE_REQUEST_SAMPLER_MTP_CANDIDATES);
  assert(lie_request_sampler_mtp_candidates(65, 64).domain ==
      LIE_REQUEST_SAMPLER_MTP_CANDIDATES);
  assert(lie_request_sampler_mtp_candidates(1, 64).domain ==
      LIE_REQUEST_SAMPLER_OK);
  assert(lie_request_sampler_mtp_candidates(64, 64).domain ==
      LIE_REQUEST_SAMPLER_OK);
  assert(lie_request_sampler_mtp_envelope(0, 64, 0, 8, 0.5f).domain ==
      LIE_REQUEST_SAMPLER_MTP_ENVELOPE);
  assert(lie_request_sampler_mtp_envelope(65, 64, 0, 8, 0.5f).domain ==
      LIE_REQUEST_SAMPLER_MTP_ENVELOPE);
  assert(lie_request_sampler_mtp_envelope(1, 64, 8, 8, 0.5f).domain ==
      LIE_REQUEST_SAMPLER_MTP_ENVELOPE);
  for (size_t i = 0; i < 5; ++i) {
    const float bad[] = {NAN, INFINITY, -INFINITY, 0.0f, 1.01f};
    assert(lie_request_sampler_mtp_envelope(1, 64, 0, 8,
        bad[i]).domain == LIE_REQUEST_SAMPLER_MTP_ENVELOPE);
  }
  assert(lie_request_sampler_mtp_envelope(1, 64, 7, 8, 1.0f).domain ==
      LIE_REQUEST_SAMPLER_OK);
}
static void sample_cycle_cases(void) {
  lie_sampling_policy policy;
  lie_sampling_policy_init(&policy);
  lie_request_sampler *state = NULL;
  assert(lie_request_sampler_create(&policy, NULL, 0, NULL, 0,
      NULL, NULL, NULL, 0, 93, &state).domain == LIE_REQUEST_SAMPLER_OK);
  const float logits[] = {3, 1, 2};
  lie_sampling_probability entries[3];
  lie_sampling_workspace workspace = {entries, 3, NULL, NULL};
  const uint8_t mask[] = {1, 0, 1};
  sample_mask_fixture f = {.mask = mask, .count = 3};
  uint32_t token = UINT32_MAX;
  assert(lie_request_sampler_sample_cycle(state, logits, 0, NULL, 0,
      sample_mask, &f, &workspace, &token).domain == LIE_REQUEST_SAMPLER_EMPTY_ROW);
  assert(!f.calls);
  if (SIZE_MAX > UINT32_MAX)
    assert(lie_request_sampler_sample_cycle(state, logits,
        (size_t)UINT32_MAX + 1, NULL, 0, sample_mask, &f,
        &workspace, &token).domain == LIE_REQUEST_SAMPLER_VOCAB_RANGE);
  assert(!f.calls);
  assert(lie_sampling_draw_defer(lie_request_sampler_draw(state), 3));
  assert(lie_request_sampler_sample_cycle(state, logits, 3, NULL, 0,
      sample_mask, &f, &workspace, &token).domain ==
      LIE_REQUEST_SAMPLER_PENDING_RANGE);
  assert(!f.calls && lie_request_sampler_draw(state)->has_pending);
  lie_sampling_draw_clear_pending(lie_request_sampler_draw(state));
  assert(lie_sampling_draw_defer(lie_request_sampler_draw(state), 2));
  f.fail = true;
  assert(lie_request_sampler_sample_cycle(state, logits, 3, NULL, 0,
      sample_mask, &f, &workspace, &token).domain ==
      LIE_REQUEST_SAMPLER_MASK_LEAF);
  assert(f.calls == 1 && f.pending && f.token == 2 &&
      lie_request_sampler_draw(state)->has_pending);
  f.fail = false;
  const uint64_t rng = lie_request_sampler_draw(state)->rng;
  assert(lie_request_sampler_sample_cycle(state, logits, 3, NULL, 0,
      sample_mask, &f, &workspace, &token).domain == LIE_REQUEST_SAMPLER_OK);
  assert(token == 2 && !lie_request_sampler_draw(state)->has_pending &&
      lie_request_sampler_draw(state)->rng == rng);
  f.count = 2;
  assert(lie_request_sampler_sample_cycle(state, logits, 3, NULL, 0,
      sample_mask, &f, &workspace, &token).domain ==
      LIE_REQUEST_SAMPLER_MASK_VOCAB);
  assert(!f.pending && lie_request_sampler_draw(state)->rng == rng);
  f.count = 3;
  assert(lie_request_sampler_sample_cycle(state, logits, 3, NULL, 0,
      sample_mask, &f, &workspace, &token).domain == LIE_REQUEST_SAMPLER_OK);
  assert(token == 0 && lie_request_sampler_draw(state)->rng == rng);
  const uint32_t compact_ids[] = {0, 2};
  const float compact_masked[] = {12, -INFINITY};
  compact_fixture c = {.prepared = compact_masked};
  assert(lie_request_sampler_compact_cycle(state, logits, 3,
      compact_ids, 2, NULL, compact_rank, &c).domain ==
      LIE_REQUEST_SAMPLER_COMPACT_SIZE);
  assert(!c.mask_calls && !c.rank_calls);
  assert(lie_request_sampler_compact_cycle(state, logits, 3,
      compact_ids, 2, compact_mask, compact_rank, &c).domain ==
      LIE_REQUEST_SAMPLER_COMPACT_SIZE);
  assert(c.mask_calls == 1 && !c.rank_calls);
  c.fail_mask = true;
  assert(lie_request_sampler_compact_cycle(state, logits, 2,
      compact_ids, 2, compact_mask, compact_rank, &c).domain ==
      LIE_REQUEST_SAMPLER_MASK_LEAF);
  assert(c.mask_calls == 2 && !c.rank_calls);
  c.fail_mask = false; c.fail_rank = true;
  assert(lie_request_sampler_compact_cycle(state, logits, 2,
      compact_ids, 2, compact_mask, compact_rank, &c).domain ==
      LIE_REQUEST_SAMPLER_COMPACT_LEAF);
  assert(c.rank_calls == 1 && c.seen_first == 12);
  c.fail_rank = false;
  assert(lie_request_sampler_compact_cycle(state, logits, 2,
      compact_ids, 2, compact_mask, compact_rank, &c).domain ==
      LIE_REQUEST_SAMPLER_OK);
  assert(c.rank_calls == 2 && lie_request_sampler_draw(state)->rng == rng);
  lie_request_sampler_destroy(state);
}

static void grammar_fixture(lie_grammar_program **program,
                            lie_grammar_vocabulary **vocabulary) {
  const lie_grammar_range rules[] = {{0, 1}}, sequences[] = {{0, 1}};
  const uint32_t symbols[] = {LIE_GRAMMAR_TERMINAL};
  uint8_t classes[32] = {0};
  classes['a' / 8] |= (uint8_t)(1u << ('a' % 8));
  lie_grammar_description grammar;
  lie_grammar_description_init(&grammar);
  grammar.rules = rules; grammar.rule_count = 1;
  grammar.sequences = sequences; grammar.sequence_count = 1;
  grammar.symbols = symbols; grammar.symbol_count = 1;
  grammar.classes = classes; grammar.class_count = 1;
  assert(lie_grammar_program_create(&grammar, program) == LIE_GRAMMAR_OK);
  const lie_token_piece pieces[] = {
      {(const uint8_t *)"a", 1, false},
      {(const uint8_t *)"b", 1, false},
      {NULL, 0, true}};
  lie_vocabulary_description vocab;
  lie_vocabulary_description_init(&vocab);
  vocab.pieces = pieces; vocab.count = 3;
  assert(lie_vocabulary_create(&vocab, vocabulary) == LIE_GRAMMAR_OK);
}
int main(void) {
  diagnostic_correlation();
  sample_cycle_cases();
  distribution_cycle_cases();
  draft_cycle_cases();
  mtp_entry_cases();
  lie_sampling_policy policy;
  lie_sampling_policy_init(&policy);
  policy.repeat_last_n = 4;
  policy.repeat_penalty = 1.1f;
  policy.frequency_penalty = 0.5f;
  lie_dry_options dry;
  lie_dry_options_init(&dry);
  dry.multiplier = 1.0f;
  dry.penalty_last_n = 4;
  lie_grammar_program *program = NULL;
  lie_grammar_vocabulary *vocabulary = NULL;
  grammar_fixture(&program, &vocabulary);
  lie_request_sampler *state = NULL, *draft = NULL;
  const uint32_t prompt[] = {1, 0};
  lie_request_sampler_result rc = lie_request_sampler_create(
      &policy, &dry, 3, NULL, 0, program, vocabulary, prompt, 2, 123, &state);
  assert(rc.domain == LIE_REQUEST_SAMPLER_OK && state);
  assert(lie_request_sampler_history(state)->token_count == 2);
  assert(lie_request_sampler_history(state)->penalty_count == 2);
  assert(lie_request_sampler_grammar(state));
  assert(lie_request_sampler_draw(state)->rng == 123);
  assert(lie_sampling_draw_defer(lie_request_sampler_draw(state), 2));
  rc = lie_request_sampler_clone(state, &draft);
  assert(rc.domain == LIE_REQUEST_SAMPLER_OK && draft);
  assert(lie_request_sampler_history(draft)->tokens !=
         lie_request_sampler_history(state)->tokens);
  assert(lie_request_sampler_grammar(draft) != lie_request_sampler_grammar(state));
  assert(lie_request_sampler_dry(draft) != lie_request_sampler_dry(state));
  uint32_t pending = 0;
  assert(lie_sampling_draw_peek(lie_request_sampler_draw(draft), &pending) && pending == 2);
  const uint32_t invalid_grammar = 1;
  rc = lie_request_sampler_accept(state, &invalid_grammar, 1);
  assert(rc.domain == LIE_REQUEST_SAMPLER_GRAMMAR && rc.detail == LIE_GRAMMAR_NO_TOKEN);
  assert(lie_request_sampler_history(state)->token_count == 2);
  assert(lie_sampling_draw_peek(lie_request_sampler_draw(state), &pending) && pending == 2);
  const uint32_t invalid_dry = 3;
  rc = lie_request_sampler_accept(state, &invalid_dry, 1);
  assert(rc.domain == LIE_REQUEST_SAMPLER_DRY && rc.detail == LIE_DRY_INVALID);
  assert(lie_request_sampler_history(state)->token_count == 2);
  rc = lie_request_sampler_reset(state, &invalid_dry, 1);
  assert(rc.domain == LIE_REQUEST_SAMPLER_DRY && rc.detail == LIE_DRY_INVALID);
  assert(lie_request_sampler_history(state)->token_count == 2);
  assert(lie_request_sampler_grammar(state));
  assert(lie_sampling_draw_peek(lie_request_sampler_draw(state), &pending) && pending == 2);
  const uint32_t accepted = 0;
  rc = lie_request_sampler_accept(state, &accepted, 1);
  assert(rc.domain == LIE_REQUEST_SAMPLER_OK);
  assert(lie_request_sampler_history(state)->token_count == 3);
  assert(lie_request_sampler_history(state)->penalties[0].generated_count == 1);
  assert(lie_grammar_complete(lie_request_sampler_grammar(state)));
  assert(lie_request_sampler_history(draft)->token_count == 2);
  lie_request_sampler_clear_constraint(draft);
  assert(!lie_request_sampler_grammar(draft));
  rc = lie_request_sampler_accept(draft, &invalid_grammar, 1);
  assert(rc.domain == LIE_REQUEST_SAMPLER_OK);
  assert(lie_request_sampler_history(draft)->token_count == 3);
  rc = lie_request_sampler_reset(state, prompt, 2);
  assert(rc.domain == LIE_REQUEST_SAMPLER_OK);
  assert(!lie_grammar_complete(lie_request_sampler_grammar(state)));
  assert(!lie_sampling_draw_peek(lie_request_sampler_draw(state), &pending));
  assert(lie_request_sampler_draw(state)->rng == 123);
  assert(lie_request_sampler_history(state)->penalty_count == 2);
  assert(lie_request_sampler_history(state)->penalties[0].generated_count == 0);
  lie_request_sampler_destroy(draft);
  lie_request_sampler_destroy(state);
  lie_request_sampler *report_state = NULL;
  policy.temperature = 2.0f;
  rc = lie_request_sampler_create(&policy, NULL, 0, NULL, 0, NULL, NULL,
                                  prompt, 2, 123, &report_state);
  assert(rc.domain == LIE_REQUEST_SAMPLER_OK);
  float row[] = {4.0f, -INFINITY, -2.0f};
  const float bias[] = {0.25f, 0.5f};
  lie_request_sampler_prepare_report(report_state);
  rc = lie_request_sampler_report(report_state, row, 3, bias, 2);
  assert(rc.domain == LIE_REQUEST_SAMPLER_OK);
  assert(row[0] == (float)((0.25 + 4.0 / (double)policy.repeat_penalty) / 2.0));
  assert(isinf(row[1]) && row[1] < 0);
  assert(row[2] == -1.0f);
  lie_sampling_probability entries[3];
  lie_sampling_workspace workspace = {entries, 3, NULL, NULL};
  uint8_t allowed[] = {1, 0, 0};
  uint32_t chosen = UINT32_MAX;
  assert(lie_sampling_draw_defer(lie_request_sampler_draw(report_state), 3));
  rc = lie_request_sampler_sample(report_state, row, 3, bias, 2,
                                  allowed, 3, &workspace, &chosen);
  assert(rc.domain == LIE_REQUEST_SAMPLER_PENDING_RANGE);
  assert(lie_request_sampler_draw(report_state)->has_pending);
  lie_sampling_draw_clear_pending(lie_request_sampler_draw(report_state));
  assert(lie_sampling_draw_defer(lie_request_sampler_draw(report_state), 2));
  rc = lie_request_sampler_sample(report_state, row, 3, bias, 2,
                                  allowed, 3, &workspace, &chosen);
  assert(rc.domain == LIE_REQUEST_SAMPLER_PENDING_CONSTRAINT);
  assert(lie_request_sampler_draw(report_state)->has_pending);
  allowed[2] = 1;
  rc = lie_request_sampler_sample(report_state, row, 3, bias, 2,
                                  allowed, 3, &workspace, &chosen);
  assert(rc.domain == LIE_REQUEST_SAMPLER_OK && chosen == 2);
  assert(!lie_request_sampler_draw(report_state)->has_pending);
  assert(lie_request_sampler_draw(report_state)->rng == 123);
  allowed[0] = allowed[2] = 0;
  rc = lie_request_sampler_sample(report_state, row, 3, bias, 2,
                                  allowed, 3, &workspace, &chosen);
  assert(rc.domain == LIE_REQUEST_SAMPLER_SAMPLE &&
         rc.detail == LIE_SAMPLING_NO_FINITE);
  assert(lie_request_sampler_draw(report_state)->rng == 123);
  allowed[0] = 1;
  rc = lie_request_sampler_sample(report_state, row, 3, bias, 2,
                                  allowed, 3, &workspace, &chosen);
  assert(rc.domain == LIE_REQUEST_SAMPLER_OK && chosen == 0);
  assert(lie_request_sampler_draw(report_state)->rng == 123);
  allowed[2] = 1;
  rc = lie_request_sampler_sample(report_state, row, 3, bias, 2,
                                  allowed, 3, &workspace, &chosen);
  assert(rc.domain == LIE_REQUEST_SAMPLER_OK && (chosen == 0 || chosen == 2));
  assert(lie_request_sampler_draw(report_state)->rng != 123);
  const lie_sampling_probability target[] = {{2, 0.75}, {0, 0.25}};
  const uint32_t proposal_ids[] = {0, 2};
  const float proposal_mass[] = {0.75f, 0.25f};
  lie_sampling_proposal_view proposal;
  lie_sampling_proposal_view_init(&proposal);
  proposal.ids = proposal_ids;
  proposal.probabilities = proposal_mass;
  proposal.count = 2;
  proposal.token = 0;
  proposal.probability = proposal_mass[0];
  lie_sampling_probability draft_entries[2], residual_entries[2];
  lie_sampling_workspace draft_workspace = {draft_entries, 2, NULL, NULL};
  lie_sampling_workspace residual_workspace = {residual_entries, 2, NULL, NULL};
  uint64_t expected_rng = lie_request_sampler_draw(report_state)->rng;
  uint32_t expected = UINT32_MAX;
  bool expected_accept = false, actual_accept = false;
  assert(lie_sampling_proposal_verify(target, 2, 3, &proposal,
      &draft_workspace, &residual_workspace, &expected_rng,
      &expected, &expected_accept) == LIE_SAMPLING_OK);
  rc = lie_request_sampler_verify_proposal(report_state, target, 2, 3, &proposal,
      &draft_workspace, &residual_workspace, &chosen, &actual_accept);
  assert(rc.domain == LIE_REQUEST_SAMPLER_OK && chosen == expected &&
         actual_accept == expected_accept);
  assert(lie_request_sampler_draw(report_state)->rng == expected_rng);
  proposal.probability = 0.5f;
  expected_rng = lie_request_sampler_draw(report_state)->rng;
  rc = lie_request_sampler_verify_proposal(report_state, target, 2, 3, &proposal,
      &draft_workspace, &residual_workspace, &chosen, &actual_accept);
  assert(rc.domain == LIE_REQUEST_SAMPLER_SAMPLE && rc.detail == LIE_SAMPLING_INVALID);
  assert(lie_request_sampler_draw(report_state)->rng == expected_rng);
  lie_request_sampler_destroy(report_state);
  lie_vocabulary_release(vocabulary);
  lie_grammar_program_release(program);
  puts("request sampler state: OK (synthetic host)");
  return 0;
}
