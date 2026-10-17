// SPDX-License-Identifier: MIT
// Host-only sampler/grammar checks against the verified source variant.
// No model forward, weights or GPU execution.
#include "src/core/sampling.hpp"
#include "src/models/qwen38_flash_next/mtp_sampling.hpp"
#include <cassert>
#include <cmath>
#include <stdexcept>
#include <string>
int main() {
  using namespace gufo::sampling;
  SamplingConfig policy;
  assert(policy.seed == -1 && policy.top_p == 1.0F &&
         policy.repeat_last_n == 64);
  assert(policy.can_use_unmodified_argmax());
  policy.temperature = 0.8F;
  policy.top_k = 1;
  assert(!policy.uses_random_sampling());
  policy.min_keep = 2;
  assert(policy.uses_random_sampling());
  policy.seed = -2;
  bool invalid_seed = false;
  try {
    policy.Validate();
  } catch (const std::invalid_argument& e) {
    invalid_seed = std::string(e.what()) ==
                   "sampling seed must be -1 or nonnegative";
  }
  assert(invalid_seed);

  // A speculative residual draw must survive a failed vocabulary check and
  // remain independent across copied request states.
  SamplerState deferred;
  bool empty_row = false;
  try { (void)deferred.Sample({}); }
  catch (const std::invalid_argument& e) {
    empty_row = std::string(e.what()) == "cannot sample an empty logit distribution";
  }
  assert(empty_row);
  deferred.DeferSample(2);
  const float short_row[] = {0, 1};
  bool rejected = false;
  try {
    (void)deferred.Sample(short_row);
  } catch (const std::invalid_argument& e) {
    rejected = std::string(e.what()) == "pending sample exceeds vocabulary";
  }
  assert(rejected && deferred.SaveDrawState().pending == 2);
  SamplerState tentative = deferred;
  const float full_row[] = {0, 1, 2};
  assert(tentative.Sample(full_row) == 2);
  assert(!tentative.SaveDrawState().pending);
  assert(deferred.SaveDrawState().pending == 2);
  tentative.CopyDrawStateFrom(deferred);
  assert(tentative.Sample(full_row) == 2);
  deferred.ResetHistory({});
  assert(!deferred.SaveDrawState().pending);

  SamplingConfig config;
  config.logit_bias = {10, -10, 0};
  SamplerState sampler(config);
  const float logits[] = {0, 3, 0};
  assert(sampler.Sample(logits) == 0);
  const auto reporting = sampler.ReportingLogits(logits);
  assert(reporting[0] == 10 && reporting[1] == -7 && reporting[2] == 0);
  config.temperature = 1;
  config.seed = 13;
  SamplerState random(config);
  assert(random.Distribution(logits).probability(0) > .999);
  auto random_rng = random.rng_state();
  const auto random_expected = random.Distribution(logits).Sample(&random_rng);
  assert(random.Sample(logits) == random_expected && random.rng_state() == random_rng);
  using gufo::models::qwen38_flash_next::DraftDecision;
  using gufo::models::qwen38_flash_next::VerifyDraft;
  const auto draft_rng = random.rng_state();
  auto draft_expected = random;
  const auto draft_token = draft_expected.Sample(logits);
  auto draft_reject = random;
  unsigned stop_calls = 0;
  assert(VerifyDraft(logits, static_cast<std::int32_t>((draft_token + 1) % 3),
      draft_reject, [&](std::int32_t) { ++stop_calls; return false; }) ==
      DraftDecision::kReject);
  assert(stop_calls == 1 && draft_reject.rng_state() == draft_rng &&
         draft_reject.history().empty());
  auto deferred_draft = random;
  deferred_draft.DeferSample(draft_token);
  assert(VerifyDraft(logits, static_cast<std::int32_t>((draft_token + 1) % 3),
      deferred_draft, [](std::int32_t) { return false; }) ==
      DraftDecision::kReject);
  assert(deferred_draft.rng_state() == draft_rng &&
         !deferred_draft.SaveDrawState().pending);
  auto draft_stop = random;
  assert(VerifyDraft(logits, static_cast<std::int32_t>((draft_token + 1) % 3),
      draft_stop, [&](std::int32_t token) {
        return token == static_cast<std::int32_t>(draft_token);
      }) ==
      DraftDecision::kStop);
  assert(draft_stop.rng_state() == draft_expected.rng_state() &&
         draft_stop.history().empty());
  auto draft_accept = random;
  assert(VerifyDraft(logits, static_cast<std::int32_t>(draft_token),
      draft_accept, [](std::int32_t) { return false; }) ==
      DraftDecision::kAccept);
  assert(draft_accept.rng_state() == draft_expected.rng_state() &&
         draft_accept.history().size() == 1 &&
         draft_accept.history().front() == draft_token);
  auto draft_stop_error = random;
  bool original_stop_error = false;
  try {
    (void)VerifyDraft(logits, static_cast<std::int32_t>(draft_token),
        draft_stop_error, [](std::int32_t) -> bool {
          throw std::runtime_error("draft stop failed");
        });
  } catch (const std::runtime_error& e) {
    original_stop_error = std::string(e.what()) == "draft stop failed";
  }
  assert(original_stop_error &&
         draft_stop_error.rng_state() == draft_expected.rng_state() &&
         draft_stop_error.history().empty());
  namespace qfn = gufo::models::qwen38_flash_next;
  qfn::MtpCandidateLogits candidates;
  auto proposal_rng = random.rng_state();
  bool candidate_error = false;
  try { (void)qfn::SampleMtpProposal(candidates, random, &proposal_rng); }
  catch (const std::invalid_argument& e) {
    candidate_error = std::string(e.what()) == "invalid MTP candidate count";
  }
  assert(candidate_error && proposal_rng == random.rng_state());
  candidates.size = qfn::kMtpCandidates + 1;
  candidate_error = false;
  try { (void)qfn::SampleMtpProposal(candidates, random, &proposal_rng); }
  catch (const std::invalid_argument& e) {
    candidate_error = std::string(e.what()) == "invalid MTP candidate count";
  }
  assert(candidate_error && proposal_rng == random.rng_state());
  qfn::MtpProposal proposal;
  const auto verify_rng = random.rng_state();
  const auto verify_error = [&](const char* expected) {
    bool matched = false;
    try { (void)qfn::VerifyMtpProposal(logits, proposal, random); }
    catch (const std::invalid_argument& e) {
      matched = std::string(e.what()) == expected;
    }
    assert(matched && random.rng_state() == verify_rng);
  };
  verify_error("invalid MTP proposal");
  proposal.size = qfn::kMtpCandidates + 1;
  proposal.token = 0; proposal.probability = 1;
  verify_error("invalid MTP proposal");
  proposal.size = 1; proposal.token = 3;
  verify_error("invalid MTP proposal");
  proposal.token = 0; proposal.probability = NAN;
  verify_error("invalid MTP proposal");
  proposal.probability = 0.5F;
  proposal.ids[0] = 0; proposal.probabilities[0] = 0.5F;
  verify_error("invalid C17 sampling row/options");
  config.top_p=0;config.logit_bias.clear();config.min_keep=1;
  SamplerState zero(config);
  assert(zero.Distribution(logits).probability(1)==1 && zero.Sample(logits)==1);
  config.min_keep=2;
  SamplerState zero_two(config);
  assert(zero_two.Distribution(logits).probability(1)>0 &&
         zero_two.Distribution(logits).probability(0)>0 &&
         zero_two.Distribution(logits).probability(2)==0);
  auto schema = gufo::json::parse(
      R"({"type":"object","properties":{"ok":{"type":"boolean","enum":[true]}},"required":["ok"],"additionalProperties":false})");
  auto grammar = JsonConstraint::Compile(schema, true);
  const std::string pieces[] = {"{",    "}",   "\"ok\"", ":",
                                "true", "bad", "",       "\"ok\":true"};
  auto vocabulary =
      std::make_shared<ConstraintVocabulary>(8, [&](uint32_t token) {
        return ConstraintVocabulary::Piece{pieces[token], token == 6};
      });
  auto state = grammar->Start();
  const unsigned tokens[] = {0, 2, 3, 4, 1};
  for (unsigned token : tokens) {
    auto allowed = vocabulary->Allowed(*grammar, state);
    assert(allowed[token] && !allowed[5] && !allowed[6]);
    state = vocabulary->Accept(*grammar, state, token);
    assert(!state.empty());
  }
  assert(grammar->Complete(state) && vocabulary->Allowed(*grammar, state)[6]);
  SamplingConfig constrained_config;
  auto writable_constraint = std::make_shared<TokenConstraint>();
  writable_constraint->grammar = grammar;
  writable_constraint->vocabulary = vocabulary;
  constrained_config.constraint = writable_constraint;
  constrained_config.seed = 7;
  constrained_config.temperature = 1.0F;
  constrained_config.repeat_penalty = 1.2F;
  constrained_config.frequency_penalty = 0.25F;
  SamplerState constrained(constrained_config, std::span<const TokenId>(tokens, 2));
  const auto first_mask = constrained.SamplingObservationAllowed();
  assert(first_mask && (*first_mask)[0] && !(*first_mask)[5]);
  const float report_row[] = {4, 3, 2, 1, 0, 9, 8, 7};
  const auto constrained_report = constrained.ReportingLogits(report_row);
  assert(constrained_report[0] == static_cast<float>(4.0 / 1.2F));
  assert(std::isinf(constrained_report[5]) && constrained_report[5] < 0);
  auto constrained_rng = constrained.rng_state();
  const auto constrained_expected = constrained.Distribution(report_row).Sample(&constrained_rng);
  assert(constrained.Sample(report_row) == constrained_expected &&
         constrained.rng_state() == constrained_rng);
  auto greedy_constraint_config = constrained_config;
  greedy_constraint_config.temperature = 0;
  SamplerState greedy_constraint(greedy_constraint_config,
                                 std::span<const TokenId>(tokens, 2));
  const auto greedy_rng = greedy_constraint.rng_state();
  assert(greedy_constraint.Distribution(report_row).best_token() ==
         greedy_constraint.Sample(report_row));
  assert(greedy_constraint.rng_state() == greedy_rng);
  const auto after_draw = constrained.rng_state();
  bool dense_mask_error = false;
  try { (void)constrained.Distribution(std::span(report_row).first(7)); }
  catch (const std::invalid_argument& e) {
    dense_mask_error = std::string(e.what()) == "invalid C17 JSON grammar input";
  }
  assert(dense_mask_error && constrained.rng_state() == after_draw);
  bool mask_size_mismatch = false;
  try { (void)constrained.Sample(std::span(report_row).first(7)); }
  catch (const std::invalid_argument& e) {
    mask_size_mismatch = std::string(e.what()) ==
        "JSON constraint vocabulary differs from logits";
  }
  assert(mask_size_mismatch && constrained.rng_state() == after_draw);
  const TokenId compact_ids[] = {0, 5};
  const float compact_logits[] = {4, 9};
  const auto compact = constrained.Distribution(compact_logits, compact_ids);
  assert(compact.probability(0) == 1 && compact.probability(1) == 0);
  bool compact_mask_error = false;
  try { (void)constrained.Distribution(compact_logits,
                                      std::span(compact_ids).first(1)); }
  catch (const std::invalid_argument& e) {
    compact_mask_error = std::string(e.what()) == "invalid C17 JSON grammar input";
  }
  assert(compact_mask_error && constrained.rng_state() == after_draw);
  const TokenId invalid_compact_ids[] = {0, 8};
  bool invalid_compact = false;
  try { (void)constrained.Distribution(compact_logits, invalid_compact_ids); }
  catch (const std::invalid_argument& e) {
    invalid_compact = std::string(e.what()) == "invalid C17 JSON grammar input";
  }
  assert(invalid_compact && constrained.rng_state() == after_draw);
  bool plain_compact_size = false;
  try { (void)random.Distribution(compact_logits,
                                  std::span(compact_ids).first(1)); }
  catch (const std::invalid_argument& e) {
    plain_compact_size = std::string(e.what()) ==
        "compact logits and token IDs differ in size";
  }
  assert(plain_compact_size);
  auto blocked_draw = constrained;
  blocked_draw.DeferSample(5);
  const auto blocked_rng = blocked_draw.rng_state();
  bool blocked_by_mask = false;
  try { (void)blocked_draw.Sample(report_row); }
  catch (const std::runtime_error& e) {
    blocked_by_mask = std::string(e.what()) ==
        "pending sample violates JSON constraint";
  }
  assert(blocked_by_mask && blocked_draw.SaveDrawState().pending == 5 &&
         blocked_draw.rng_state() == blocked_rng);
  auto speculative = constrained;
  bool bad_token = false;
  try { speculative.Accept(5); } catch (const std::runtime_error&) { bad_token = true; }
  assert(bad_token && speculative.history().size() == 2);
  assert(speculative.SamplingObservationAllowed() == first_mask);
  speculative.Accept(0);
  assert(speculative.history().size() == 3 && constrained.history().size() == 2);
  const auto second_mask = speculative.SamplingObservationAllowed();
  assert(second_mask && (*second_mask)[2] && !(*second_mask)[5]);
  auto unconstrained = speculative.WithoutConstraint();
  assert(!unconstrained.SamplingObservationAllowed());
  assert(unconstrained.history().size() == 3);
  speculative.ResetHistory({});
  assert(speculative.history().empty() && speculative.SamplingObservationAllowed() == first_mask);
  auto parameters = gufo::json::parse(
      R"({"type":"object","properties":{"path":{"type":"string","enum":["a"]}},"required":["path"],"additionalProperties":false})");
  auto tool = JsonConstraint::Compile(parameters, true);
  auto calls =
      JsonConstraint::WithTools(nullptr, {{"read", tool}}, true, false);
  auto tool_vocab =
      std::make_shared<ConstraintVocabulary>(3, [](uint32_t token) {
        return ConstraintVocabulary::Piece{
            token == 0 ? "<tool_call>{\"name\":\"read\",\"arguments\":{"
                         "\"path\":\"a\"}}</tool_call>"
            : token == 1 ? "wrong"
                         : "",
            token == 2};
      });
  auto start = calls->Start();
  auto allowed = tool_vocab->Allowed(*calls, start);
  assert(allowed[0] && !allowed[1] && !allowed[2]);
  auto completed = tool_vocab->Accept(*calls, start, 0);
  assert(calls->Complete(completed) &&
         tool_vocab->Allowed(*calls, completed)[2]);
}
