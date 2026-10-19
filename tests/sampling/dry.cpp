// SPDX-License-Identifier: MIT
// Synthetic provider-to-core integration, never model/GPU qualification.
#include "src/core/sampling.hpp"
#include "src/models/qwen38_flash_next/mtp_sampling.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
using namespace gufo::sampling;
int main() {
  SamplingConfig neutral;
  assert(neutral.can_use_unmodified_argmax());
  auto dry=std::make_shared<lie_gufo::DryConfig>();
  lie_dry_options_init(&dry->options);
  dry->options.multiplier=2;
  dry->vocabulary=6;
  dry->breakers=std::make_shared<const std::vector<lie_dry_breaker>>();
  SamplingConfig c; c.dry=dry;c.seed=42;
#if !LIE_C17_SAMPLING
  bool refused=false;
  try { SamplerState unsupported(c); }
  catch (const std::invalid_argument &) {refused=true;}
  assert(refused);
  puts("DRY explicit refusal with C17 sampler OFF: HOST-NOT-INFERENCE");
#else
  assert(c.penalties_enabled() && !c.can_use_unmodified_argmax());
  const uint32_t prompt[]={0,1,2,0,1};
  const float logits[]={0,0,1,0,0,0};
  SamplerState s(c,prompt);
  assert(s.Sample(logits)==0 && s.Distribution(logits).best_token()==0);
  assert(s.ReportingLogits(logits)[2]==-1);
  assert(BuildDistribution(logits,c,prompt).best_token()==0);
  const uint32_t ids[]={2,4,3};const float compact[]={1,0,0};
  auto compact_dist=s.Distribution(compact,ids);
  assert(compact_dist.best_token()==1); // compact position; model ID 4
  auto peer=s;
  s.Accept(3);
  assert(s.Sample(logits)==2 && peer.Sample(logits)==0);
  s.ResetHistory(prompt);
  assert(s.Sample(logits)==peer.Sample(logits));
  auto assigned=SamplerState{};assigned=s;
  assigned.Accept(5);
  assert(assigned.Sample(logits)==2 && s.Sample(logits)==0);
  c.temperature=1;
  SamplerState random(c,prompt);
  auto dist=random.Distribution(logits);
  const double z=5+std::exp(-1.0);
  assert(std::abs(dist.probability(2)-std::exp(-1.0)/z)<1e-15);
  const auto before=random.rng_state();
  auto compared=random;auto expected_rng=before;
  const auto expected_token=dist.Sample(&expected_rng);
  assert(compared.Sample(logits)==expected_token && compared.rng_state()==expected_rng);
  auto speculative=random;
  (void)speculative.Sample(logits);speculative.Accept(4);
  assert(random.rng_state()==before && random.ReportingLogits(logits)[2]==-1);
  namespace qfn=gufo::models::qwen38_flash_next;
  qfn::MtpCandidateLogits candidates;
  candidates.size=3;candidates.ids={2,4,3};candidates.logits={1,0,0};
  for(uint64_t seed=1;seed<64;++seed) {
    auto tentative=random;auto rng=seed;
    auto q=qfn::SampleMtpProposal(candidates,tentative,&rng);
    tentative.SetRngState(rng);
    auto decision=qfn::VerifyMtpProposal(logits,q,tentative);
    assert(decision.token<6);
    assert(random.rng_state()==before && random.ReportingLogits(logits)[2]==-1);
  }
  auto grammar=JsonConstraint::Compile(gufo::json::parse(R"({"type":"object","properties":{"c":{"type":"boolean","const":true}},"required":["c"],"additionalProperties":false})"),true);
  const std::string pieces[]={"{\"a\":true}","{\"b\":true}","{\"c\":true}","{\"d\":true}","{\"e\":true}",""};
  auto vocabulary=std::make_shared<ConstraintVocabulary>(6,[&](uint32_t t){
    return ConstraintVocabulary::Piece{pieces[t],t==5};
  });
  auto constraint=std::make_shared<TokenConstraint>();
  constraint->grammar=grammar;constraint->vocabulary=vocabulary;c.constraint=constraint;
  for(float temperature:{0.f,1.f}) {
    c.temperature=temperature;SamplerState masked(c,prompt);
    assert(masked.Sample(logits)==2);
    const auto report=masked.ReportingLogits(logits);
    assert(std::isinf(report[0]) && report[0]<0 && report[2]==-1);
  }
  puts("DRY dense/compact/greedy/grammar/logprobs/MTP/clone/reset: HOST-NOT-INFERENCE");
#endif
}
