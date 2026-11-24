// SPDX-License-Identifier: MIT
// HOST-NOT-INFERENCE: observation lifetimes and unmodified numerical draws.
#include "gufo_sampling_observer.hpp"
#include "src/core/json.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <optional>
#include <thread>
#include <barrier>
using namespace gufo::sampling;
using ObserverSampler = lie_gufo::QwenRequestSampler;
namespace qfn = gufo::models::qwen38_flash_next;
struct Saved {
  lie_sampling_observation event{};
  std::vector<float> logits, probabilities;
  std::vector<uint32_t> mapping, history, proposal;
  std::vector<uint8_t> allowed;
  std::vector<lie_sampling_penalty> penalties;
  unsigned calls{};
};
static void save(void *context, const lie_sampling_observation *event) {
  auto &saved = *static_cast<Saved *>(context);
  assert(lie_gufo::sampling_observer_callback);
  assert(event->abi_version == LIE_SAMPLING_OBSERVER_ABI && event->struct_bytes == sizeof(*event));
  assert(event->logits && event->logit_count);
  saved.event = *event; ++saved.calls;
  saved.logits.assign(event->logits, event->logits + event->logit_count);
  saved.mapping.clear(); saved.allowed.clear(); saved.history.clear(); saved.penalties.clear();
  saved.proposal.clear(); saved.probabilities.clear();
  if (event->logit_ids) saved.mapping.assign(event->logit_ids, event->logit_ids + event->logit_count);
  if (event->allowed_count) saved.allowed.assign(event->allowed, event->allowed + event->allowed_count);
  if (event->history_count) saved.history.assign(event->history, event->history + event->history_count);
  if (event->penalty_count) saved.penalties.assign(event->penalties, event->penalties + event->penalty_count);
  if (event->proposal_count) {
    saved.proposal.assign(event->proposal_ids, event->proposal_ids + event->proposal_count);
    saved.probabilities.assign(event->proposal_probabilities, event->proposal_probabilities + event->proposal_count);
  }
  // Keep scalar fields; explicitly discard every borrowed pointer on return.
  saved.event.logits = nullptr; saved.event.logit_ids = nullptr; saved.event.allowed = nullptr;
  saved.event.history = nullptr; saved.event.penalties = nullptr;
  saved.event.proposal_ids = nullptr; saved.event.proposal_probabilities = nullptr;
}
static void target(void) {
  const std::vector<float> logits{.2f, 1.1f, -.4f, .8f, -.9f};
  const std::vector<uint32_t> prompt{1, 2, 1};
  for (unsigned profile = 0; profile < 6; ++profile) {
    SamplingConfig config; config.seed = 123; config.temperature = profile ? 1 : 0;
    config.top_k = profile == 2 ? 3 : 0; config.top_p = profile == 3 ? .8f : 1;
    config.min_p = profile == 1 ? .05f : 0;
    config.frequency_penalty = profile == 4 ? .4f : profile == 5 ? -.3f : 0;
    config.presence_penalty = profile == 4 ? .2f : profile == 5 ? -.1f : 0;
    ObserverSampler original(config, prompt), observed = original;
    Saved saved; const lie_sampling_observer observer{LIE_SAMPLING_OBSERVER_ABI, sizeof(observer), save, &saved};
    for (unsigned step = 0; step < 32; ++step) {
      const auto before = observed.rng_state();
      const auto expected = original.Sample(logits);
      uint32_t token;
      { lie_gufo::SamplingObservationScope scope(&observer); token = lie_gufo::observed_target_draw(observed, logits); }
      assert(!lie_gufo::sampling_observer && !lie_gufo::sampling_observer_callback);
      assert(token == expected && original.rng_state() == observed.rng_state());
      assert(saved.event.kind == LIE_SAMPLING_OBSERVE_TARGET_DRAW && saved.event.token == token);
      assert(saved.event.rng_before == before && saved.event.rng_after == observed.rng_state());
      assert(!saved.event.deferred && saved.logits == logits && saved.allowed.empty());
      assert(std::ranges::equal(saved.history, observed.history()));
      const auto penalties = observed.penalties(); assert(saved.penalties.size() == penalties.size());
      for (size_t i = 0; i < penalties.size(); ++i)
        assert(saved.penalties[i].token == penalties[i].token &&
               saved.penalties[i].generated_count == penalties[i].generated_count &&
               saved.penalties[i].repeated == penalties[i].repeated);
      original.Accept(token); observed.Accept(token);
    }
    assert(saved.calls == 32);
    auto fresh = original;
    assert(lie_gufo::observed_target_draw(fresh, logits) == original.Sample(logits));
    assert(saved.calls == 32); // Inactive observer does no capture work.
  }
}
static void proposal(void) {
  SamplingConfig config; config.temperature = 1; config.seed = 123; config.min_p = .05f;
  config.frequency_penalty = .4f; config.presence_penalty = .2f;
  const uint32_t initial[]{1, 3}; ObserverSampler sampler(config, initial); sampler.Accept(2);
  qfn::MtpCandidateLogits candidates; candidates.size = 4;
  candidates.ids = {3, 0, 2, 1}; candidates.logits = {1, .8f, -.2f, .3f};
  const float target[]{1, 2, .4f, -.5f};
  Saved saved; const lie_sampling_observer observer{LIE_SAMPLING_OBSERVER_ABI, sizeof(observer), save, &saved};
  unsigned accepted = 0, rejected = 0;
  for (uint64_t seed = 1; seed <= 64; ++seed) {
    auto expected_rng = seed, actual_rng = seed;
    const auto expected = qfn::SampleMtpProposal(candidates, sampler, &expected_rng);
    qfn::MtpProposal actual;
    { lie_gufo::SamplingObservationScope scope(&observer); actual = lie_gufo::observed_mtp_proposal(candidates, sampler, &actual_rng); }
    assert(actual_rng == expected_rng && actual.token == expected.token && actual.probability == expected.probability);
    assert(actual.ids == expected.ids && actual.probabilities == expected.probabilities && actual.size == expected.size);
    assert(saved.event.kind == LIE_SAMPLING_OBSERVE_PROPOSAL && saved.event.rng_before == seed && saved.event.rng_after == actual_rng);
    assert(saved.mapping == std::vector<uint32_t>(candidates.ids.begin(), candidates.ids.begin() + candidates.size));
    assert(saved.proposal == std::vector<uint32_t>(actual.ids.begin(), actual.ids.begin() + actual.size));
    assert(saved.probabilities == std::vector<float>(actual.probabilities.begin(), actual.probabilities.begin() + actual.size));
    double total = 0; for (const auto mass : saved.probabilities) total += mass; assert(total == 1);
    auto original = sampler, observed = sampler; original.SetRngState(seed); observed.SetRngState(seed);
    const auto result = qfn::VerifyMtpProposal(target, expected, original);
    qfn::MtpVerification verified;
    { lie_gufo::SamplingObservationScope scope(&observer); verified = lie_gufo::observed_mtp_verify(target, actual, observed); }
    assert(verified.token == result.token && verified.accepted == result.accepted && original.rng_state() == observed.rng_state());
    assert(saved.event.kind == LIE_SAMPLING_OBSERVE_VERIFICATION && saved.event.token == verified.token &&
           saved.event.accepted == verified.accepted && saved.event.rng_before == seed && saved.event.rng_after == observed.rng_state());
    if (verified.accepted) ++accepted; else ++rejected;
  }
  assert(accepted && rejected && saved.calls == 128);
}
static void grammar_and_deferred(void) {
  const std::string pieces[]{"{", "}", "\"ok\"", ":", "true", "wrong", "", "{\"ok\":true}"};
  auto constraint = std::make_shared<TokenConstraint>();
  constraint->grammar = JsonConstraint::Compile(gufo::json::parse(
      R"({"type":"object","properties":{"ok":{"type":"boolean","enum":[true]}},"required":["ok"],"additionalProperties":false})"), true);
  constraint->vocabulary = std::make_shared<ConstraintVocabulary>(8, [&](uint32_t token) {
    return ConstraintVocabulary::Piece{pieces[token], token == 6};
  });
  SamplingConfig config; config.temperature = 1; config.seed = 123; config.constraint = constraint;
  ObserverSampler sampler(config);
  const float logits[]{1, 2, 3, 4, 5, 6, 7, 8};
  Saved saved; const lie_sampling_observer observer{LIE_SAMPLING_OBSERVER_ABI, sizeof(observer), save, &saved};
  // Force q outside the initial target grammar: residual chooses an allowed ID.
  qfn::MtpProposal q; q.size = 1; q.ids[0] = q.token = 5; q.probabilities[0] = q.probability = 1;
  qfn::MtpVerification result;
  { lie_gufo::SamplingObservationScope scope(&observer); result = lie_gufo::observed_mtp_verify(logits, q, sampler); }
  assert(!result.accepted && saved.allowed.size() == 8 && saved.allowed[result.token]);
  assert(!saved.allowed[5] && !saved.allowed[6]);
  auto expected = sampler; expected.DeferSample(result.token); sampler.DeferSample(result.token);
  const auto before = sampler.rng_state();
  { lie_gufo::SamplingObservationScope scope(&observer); assert(lie_gufo::observed_target_draw(sampler, logits) == expected.Sample(logits)); }
  assert(saved.event.deferred && saved.event.rng_before == before && saved.event.rng_after == before);
  assert(sampler.rng_state() == expected.rng_state());
  sampler.Accept(result.token); // The saved mask remains owned and valid.
  assert(saved.allowed.size() == 8 && saved.allowed[result.token]);
  auto draft = sampler.WithoutConstraint();
  qfn::MtpCandidateLogits candidates; candidates.size = 2; candidates.ids = {0, 5}; candidates.logits = {1, 2};
  uint64_t rng = 9;
  { lie_gufo::SamplingObservationScope scope(&observer); (void)lie_gufo::observed_mtp_proposal(candidates, draft, &rng); }
  assert(saved.allowed.empty());
}
static void throwing_callback(void *, const lie_sampling_observation *) { throw std::runtime_error("owned observer failure"); }
static void exception_cleanup(void) {
  ObserverSampler sampler; const float logits[]{1, 2};
  const lie_sampling_observer observer{LIE_SAMPLING_OBSERVER_ABI, sizeof(observer), throwing_callback, nullptr};
  bool threw = false;
  try { lie_gufo::SamplingObservationScope scope(&observer); (void)lie_gufo::observed_target_draw(sampler, logits); }
  catch (const std::runtime_error &) { threw = true; }
  assert(threw && !lie_gufo::sampling_observer && !lie_gufo::sampling_observer_callback);
  assert(lie_gufo::observed_target_draw(sampler, logits) == 1);
}
static void copied_configuration(void) {
  ObserverSampler sampler; const float logits[]{1, 2}; Saved saved;
  lie_sampling_observer observer{LIE_SAMPLING_OBSERVER_ABI, sizeof(observer), save, &saved};
  { lie_gufo::SamplingObservationScope scope(&observer);
    observer.observe = nullptr; observer.context = nullptr;
    assert(lie_gufo::observed_target_draw(sampler, logits) == 1);
    assert(saved.calls == 1);
  }
  assert(!lie_gufo::sampling_observer);
}
struct ScopedSaved {
  std::array<unsigned, LIE_DECODE_MAX_ROWS> calls{};
  unsigned missed{};
  size_t last_missed_row{};
  lie_sampling_observation_kind kind{};
  bool deferred{}, throw_observe{}, throw_missed{};
};
static void scoped_save(void *context, size_t row, const lie_sampling_observation *event,
                         const lie_sampling_scope_controls *controls) {
  auto &s = *static_cast<ScopedSaved *>(context);
  assert(lie_gufo::sampling_observer_callback && row < s.calls.size());
  assert(controls && controls->abi_version == LIE_SAMPLING_SCOPE_ABI &&
         controls->struct_bytes == sizeof(*controls) && controls->policy.temperature == 1);
  ++s.calls[row]; s.kind = event->kind; s.deferred = event->deferred;
  if (s.throw_observe) throw std::runtime_error("passive capture failure");
}
static void scoped_missed(void *context, size_t row, lie_status reason) {
  auto &s = *static_cast<ScopedSaved *>(context);
  assert(lie_gufo::sampling_observer_callback && reason != LIE_OK);
  ++s.missed; s.last_missed_row = row;
  if (s.throw_missed) throw std::runtime_error("passive failure callback failure");
}
static void scoped_clones_and_failures(void) {
  SamplingConfig config; config.temperature = 1; config.seed = 123;
  ObserverSampler a(config), b(config), expected_a(a), expected_b(b);
  std::array<ObserverSampler *, 2> roots{&a, &b};
  ScopedSaved saved;
  lie_sampling_scope_observer observer{LIE_SAMPLING_SCOPE_ABI, sizeof(observer),
                                       scoped_save, scoped_missed, &saved};
  const bool supported = lie_gufo::set_sampling_diagnostic_tag(a, 37);
#ifdef LIE_EXPECT_SELECTED_SAMPLING_SCOPE
  assert(supported);
#endif
  if (!supported) {
    lie_gufo::ScopedSamplingObservation scope(observer, std::span(roots));
    assert(scope.status() == LIE_UNSUPPORTED && !lie_gufo::sampling_observation_active());
    return;
  }
  assert(lie_gufo::set_sampling_diagnostic_tag(b, 38));
  const float logits[]{.2f, 1.1f, -.4f};
  std::optional<ObserverSampler> escaped;
  std::uint64_t expired_tag = 0;
  {
    lie_gufo::ScopedSamplingObservation scope(observer, std::span(roots));
    assert(scope.status() == LIE_OK);
    const auto tag_a = lie_gufo::sampling_diagnostic_tag(a);
    const auto tag_b = lie_gufo::sampling_diagnostic_tag(b);
    assert(tag_a && tag_b && tag_a != tag_b);
    lie_gufo::ScopedSamplingObservation nested(observer, std::span(roots));
    assert(nested.status() == LIE_INVALID && lie_gufo::sampling_diagnostic_tag(a) == tag_a);
    const auto t_a = lie_gufo::observed_target_draw(a, logits);
    const auto t_b = lie_gufo::observed_target_draw(b, logits);
    assert(t_a == expected_a.Sample(logits) && t_b == expected_b.Sample(logits));
    a.Accept(t_a); expected_a.Accept(t_a); b.Accept(t_b); expected_b.Accept(t_b);
    auto draft = a.WithoutConstraint();
    auto moved = std::move(draft);
    assert(lie_gufo::sampling_diagnostic_tag(moved) == tag_a);
    qfn::MtpCandidateLogits candidates; candidates.size = 3;
    candidates.ids = {2, 0, 1}; candidates.logits = {.3f, 1, -.2f};
    uint64_t expected_rng = 29, actual_rng = 29;
    const auto expected_q = qfn::SampleMtpProposal(candidates, moved, &expected_rng);
    const auto q = lie_gufo::observed_mtp_proposal(candidates, moved, &actual_rng);
    assert(q.token == expected_q.token && q.probabilities == expected_q.probabilities &&
           actual_rng == expected_rng && saved.kind == LIE_SAMPLING_OBSERVE_PROPOSAL);
    const auto expected_v = qfn::VerifyMtpProposal(logits, q, expected_b);
    const auto v = lie_gufo::observed_mtp_verify(logits, q, b);
    assert(v.token == expected_v.token && v.accepted == expected_v.accepted &&
           b.rng_state() == expected_b.rng_state());
    a.DeferSample(0); expected_a.DeferSample(0);
    assert(lie_gufo::observed_target_draw(a, logits) == expected_a.Sample(logits));
    assert(saved.deferred && a.rng_state() == expected_a.rng_state());
    assert(saved.calls[0] == 3 && saved.calls[1] == 2 && !saved.missed);
    ObserverSampler orphan(config), expected_orphan(orphan);
    assert(lie_gufo::observed_target_draw(orphan, logits) == expected_orphan.Sample(logits));
    assert(orphan.rng_state() == expected_orphan.rng_state());
    assert(saved.missed == 1 && saved.last_missed_row == SIZE_MAX);
    saved.throw_observe = true; saved.throw_missed = true;
    assert(lie_gufo::observed_target_draw(a, logits) == expected_a.Sample(logits));
    assert(a.rng_state() == expected_a.rng_state() && saved.missed == 2);
    assert(!lie_gufo::sampling_observer_callback);
    const auto info = scope.info();
    assert(info.rows == 2 && info.observed_events == 5 && info.missed_events == 2 && info.capture_failed);
    escaped = a; expired_tag = tag_a;
  }
  assert(!lie_gufo::sampling_observation_active() && !lie_gufo::sampling_observer_callback);
  assert(lie_gufo::sampling_diagnostic_tag(a) == 37 && lie_gufo::sampling_diagnostic_tag(b) == 38);
  assert(lie_gufo::sampling_diagnostic_tag(*escaped) == expired_tag);
  saved = {};
  {
    lie_gufo::ScopedSamplingObservation scope(observer, std::span(roots));
    assert(scope.status() == LIE_OK && lie_gufo::sampling_diagnostic_tag(a) != expired_tag);
    auto expected = *escaped;
    assert(lie_gufo::observed_target_draw(*escaped, logits) == expected.Sample(logits));
    assert(escaped->rng_state() == expected.rng_state() && saved.missed == 1 &&
           saved.last_missed_row == SIZE_MAX && !saved.calls[0] && !saved.calls[1]);
  }
  assert(lie_gufo::sampling_diagnostic_tag(a) == 37);
  {
    auto copy = observer;
    lie_gufo::ScopedSamplingObservation scope(copy, std::span(roots));
    assert(scope.status() == LIE_OK);
    copy.observe = nullptr; copy.context = nullptr;
    auto expected = a;
    assert(lie_gufo::observed_target_draw(a, logits) == expected.Sample(logits));
  }
  std::array<ObserverSampler *, 2> duplicate{&a, &a}, missing{&a, nullptr};
  for (auto invalid_roots : {duplicate, missing}) {
    lie_gufo::ScopedSamplingObservation refused(observer, std::span(invalid_roots));
    assert(refused.status() == LIE_INVALID && !lie_gufo::sampling_observation_active());
    assert(lie_gufo::sampling_diagnostic_tag(a) == 37);
  }
  std::array<ObserverSampler *, LIE_DECODE_MAX_ROWS + 1> too_many{};
  lie_gufo::ScopedSamplingObservation oversized(observer, std::span(too_many));
  assert(oversized.status() == LIE_INVALID && !lie_gufo::sampling_observation_active());
  std::span<ObserverSampler *> empty;
  lie_gufo::ScopedSamplingObservation absent(observer, empty);
  assert(absent.status() == LIE_INVALID && !lie_gufo::sampling_observation_active());
  observer.observe = nullptr;
  lie_gufo::ScopedSamplingObservation invalid(observer, std::span(roots));
  assert(invalid.status() == LIE_INVALID && !lie_gufo::sampling_observation_active());
}
static void scoped_thread_isolation(void) {
  SamplingConfig config; config.temperature = 1; config.seed = 391;
  ObserverSampler probe(config);
  if (!lie_gufo::set_sampling_diagnostic_tag(probe, 1)) return;
  std::barrier barrier(2);
  std::array<uint64_t, 2> tags{};
  auto run = [&](size_t index) {
    ObserverSampler sampler(config), original(sampler);
    std::array<ObserverSampler *, 1> roots{&sampler};
    ScopedSaved saved;
    lie_sampling_scope_observer observer{LIE_SAMPLING_SCOPE_ABI, sizeof(observer),
                                        scoped_save, scoped_missed, &saved};
    {
      lie_gufo::ScopedSamplingObservation scope(observer, std::span(roots));
      assert(scope.status() == LIE_OK);
      tags[index] = lie_gufo::sampling_diagnostic_tag(sampler);
      barrier.arrive_and_wait();
      const float logits[]{.4f, -.1f, 2};
      for (unsigned i = 0; i < 32; ++i) {
        auto chosen = lie_gufo::observed_target_draw(sampler, logits);
        assert(chosen == original.Sample(logits) && sampler.rng_state() == original.rng_state());
        sampler.Accept(chosen); original.Accept(chosen);
      }
      assert(saved.calls[0] == 32 && !saved.calls[1] && !saved.missed);
      assert(scope.info().observed_events == 32 && !scope.info().capture_failed);
    }
    assert(!lie_gufo::sampling_observation_active() && !lie_gufo::sampling_diagnostic_tag(sampler));
  };
  std::thread first(run, 0), second(run, 1); first.join(); second.join();
  assert(tags[0] && tags[1] && tags[0] != tags[1]);
  assert(!lie_gufo::sampling_observation_active());
}
static void scoped_dry_window(void) {
#if LIE_C17_SAMPLING
  SamplingConfig config;config.temperature=1;config.seed=91;config.repeat_last_n=0;
  auto dry=std::make_shared<lie_gufo::DryConfig>();
  lie_dry_options_init(&dry->options);dry->options.multiplier=1;
  dry->options.penalty_last_n=4;dry->vocabulary=8;
  dry->breakers=std::make_shared<const std::vector<lie_dry_breaker>>();config.dry=dry;
  const uint32_t prefix[]={1,2,3,4,5};
  ObserverSampler sampler(config,prefix),original(sampler);
  if(!lie_gufo::set_sampling_diagnostic_tag(sampler,0))return;
  struct Context {std::vector<uint32_t> window;unsigned calls=0;} saved;
  lie_sampling_scope_observer observer{LIE_SAMPLING_SCOPE_ABI,sizeof(observer),
    +[](void *context,size_t row,const lie_sampling_observation *event,
         const lie_sampling_scope_controls *controls){
      auto &s=*static_cast<Context *>(context);assert(row==0&&controls->dry);
      assert(event->history_count==0); // Repeat history is not the DRY window.
      s.window.clear();
      for(unsigned part=0;part<2;++part)if(controls->dry_history.counts[part])
        s.window.insert(s.window.end(),controls->dry_history.spans[part],
          controls->dry_history.spans[part]+controls->dry_history.counts[part]);
      ++s.calls;
    },+[](void *,size_t,lie_status){assert(false);},&saved};
  std::array<ObserverSampler *,1> roots{&sampler};
  const float logits[]={0,0,0,0,0,0,0,0};
  std::vector<uint32_t> history(prefix,prefix+5);
  lie_gufo::ScopedSamplingObservation scope(observer,std::span(roots));
  assert(scope.status()==LIE_OK);
  for(unsigned i=0;i<9;++i){
    auto token=lie_gufo::observed_target_draw(sampler,logits);
    assert(token==original.Sample(logits)&&sampler.rng_state()==original.rng_state());
    assert(saved.window==std::vector<uint32_t>(history.end()-4,history.end()));
    sampler.Accept(token);original.Accept(token);history.push_back(token);
  }
  assert(saved.calls==9&&!scope.info().capture_failed);
#endif
}
int main() {
  target(); proposal(); grammar_and_deferred(); exception_cleanup(); copied_configuration();
  scoped_clones_and_failures();
  scoped_thread_isolation();
  scoped_dry_window();
  std::puts("SAMPLING_OBSERVER_LIFETIME_RNG_MASK_PROPOSAL_RESIDUAL_PASS_HOST_NOT_INFERENCE");
}
