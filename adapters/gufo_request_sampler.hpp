// SPDX-License-Identifier: MIT
// Transitional exception/span facade. Request state transitions belong to C17.
#ifndef LIE_GUFO_REQUEST_SAMPLER_HPP
#define LIE_GUFO_REQUEST_SAMPLER_HPP
#include "lie/request_sampler.h"
#include "gufo_sampling_storage.hpp"
#include "gufo_dry.hpp"
#include "gufo_grammar_vocabulary.hpp"
#include <new>
#include <span>
#include <stdexcept>
#include <utility>
namespace lie_gufo {
inline void request_sampler_check(lie_request_sampler_result result) {
  switch (result.domain) {
  case LIE_REQUEST_SAMPLER_OK: return;
  case LIE_REQUEST_SAMPLER_HISTORY:
    storage_history_check(static_cast<lie_sampling_history_status>(result.detail)); return;
  case LIE_REQUEST_SAMPLER_DRY:
    dry_check(static_cast<lie_dry_status>(result.detail)); return;
  case LIE_REQUEST_SAMPLER_GRAMMAR:
    vocabulary_check(static_cast<lie_grammar_status>(result.detail)); return;
  case LIE_REQUEST_SAMPLER_RESOURCE: throw std::bad_alloc();
  case LIE_REQUEST_SAMPLER_SAMPLE:
    if (result.detail == LIE_SAMPLING_INVALID)
      throw std::invalid_argument("invalid C17 sampling row/options");
    if (result.detail == LIE_SAMPLING_RESOURCE) throw std::bad_alloc();
    if (result.detail == LIE_SAMPLING_NO_FINITE)
      throw std::runtime_error("logit distribution contains no finite values");
    throw std::runtime_error("sampling penalties or normalization produced a non-finite value");
  case LIE_REQUEST_SAMPLER_PENDING_RANGE:
    throw std::invalid_argument("pending sample exceeds vocabulary");
  case LIE_REQUEST_SAMPLER_PENDING_CONSTRAINT:
    throw std::runtime_error("pending sample violates JSON constraint");
  case LIE_REQUEST_SAMPLER_EMPTY_ROW:
    throw std::invalid_argument("cannot sample an empty logit distribution");
  case LIE_REQUEST_SAMPLER_VOCAB_RANGE:
    throw std::invalid_argument("logit distribution exceeds token ID range");
  case LIE_REQUEST_SAMPLER_MASK_VOCAB:
    throw std::invalid_argument("JSON constraint vocabulary differs from logits");
  case LIE_REQUEST_SAMPLER_MASK_LEAF:
    throw std::logic_error("sampling mask callback failed without an exception");
  case LIE_REQUEST_SAMPLER_COMPACT_SIZE:
    throw std::invalid_argument("compact logits and token IDs differ in size");
  case LIE_REQUEST_SAMPLER_COMPACT_LEAF:
    throw std::logic_error("compact rank callback failed without an exception");
  case LIE_REQUEST_SAMPLER_DISTRIBUTION_LEAF:
    throw std::logic_error("dense distribution callback failed without an exception");
  case LIE_REQUEST_SAMPLER_DRAFT_LEAF:
    throw std::logic_error("draft verification callback failed without an exception");
  case LIE_REQUEST_SAMPLER_MTP_CANDIDATES:
    throw std::invalid_argument("invalid MTP candidate count");
  case LIE_REQUEST_SAMPLER_MTP_ENVELOPE:
    throw std::invalid_argument("invalid MTP proposal");
  case LIE_REQUEST_SAMPLER_INVALID:
    throw std::invalid_argument("invalid C17 request sampler state");
  }
  throw std::logic_error("unknown C17 request sampler status");
}
class OwnedRequestSampler {
  lie_request_sampler *state_{};
public:
  OwnedRequestSampler() = default;
  OwnedRequestSampler(const lie_sampling_policy &policy,
                      const std::shared_ptr<const DryConfig> &dry_config,
                      const std::shared_ptr<const gufo::sampling::TokenConstraint> &grammar_config,
                      std::span<const uint32_t> initial, uint64_t rng) {
    const auto *constraint = grammar_config.get();
    const auto *dry = dry_config.get();
    request_sampler_check(lie_request_sampler_create(
      &policy,
      dry ? &dry->options : nullptr, dry ? dry->vocabulary : 0,
      dry && dry->breakers ? dry->breakers->data() : nullptr,
      dry && dry->breakers ? dry->breakers->size() : 0,
      constraint ? constraint->NativeProgram() : nullptr,
      constraint ? constraint->NativeVocabulary() : nullptr,
      initial.data(), initial.size(), rng, &state_));
  }
  ~OwnedRequestSampler() { lie_request_sampler_destroy(state_); }
  OwnedRequestSampler(const OwnedRequestSampler &other) {
    if (other.state_) request_sampler_check(lie_request_sampler_clone(other.state_, &state_));
  }
  OwnedRequestSampler &operator=(const OwnedRequestSampler &other) {
    if (this != &other) { OwnedRequestSampler next(other); swap(next); }
    return *this;
  }
  OwnedRequestSampler(OwnedRequestSampler &&other) noexcept
    : state_(std::exchange(other.state_, nullptr)) {}
  OwnedRequestSampler &operator=(OwnedRequestSampler &&other) noexcept {
    if (this != &other) {
      lie_request_sampler_destroy(state_);
      state_ = std::exchange(other.state_, nullptr);
    }
    return *this;
  }
  void swap(OwnedRequestSampler &other) noexcept { std::swap(state_, other.state_); }
  void reset(std::span<const uint32_t> ids) {
    request_sampler_check(lie_request_sampler_reset(state_, ids.data(), ids.size()));
  }
  void accept(std::span<const uint32_t> ids) {
    request_sampler_check(lie_request_sampler_accept(state_, ids.data(), ids.size()));
  }
  void clearConstraint() noexcept { lie_request_sampler_clear_constraint(state_); }
  std::span<const uint32_t> tokens() const noexcept {
    const auto *h = lie_request_sampler_history(state_);
    return h ? std::span<const uint32_t>(h->tokens, h->token_count)
             : std::span<const uint32_t>{};
  }
  std::span<const lie_sampling_penalty> penalties() const noexcept {
    const auto *h = lie_request_sampler_history(state_);
    return h ? std::span<const lie_sampling_penalty>(h->penalties, h->penalty_count)
             : std::span<const lie_sampling_penalty>{};
  }
  lie_dry_state *dry() const noexcept { return lie_request_sampler_dry(state_); }
  lie_sampling_draw_state *draw() const noexcept { return lie_request_sampler_draw(state_); }
  std::uint64_t diagnosticTag() const noexcept {
    return lie_request_sampler_diagnostic_tag(state_);
  }
  bool setDiagnosticTag(std::uint64_t tag) noexcept {
    return lie_request_sampler_set_diagnostic_tag(state_, tag);
  }
  void prepareReport() const noexcept { lie_request_sampler_prepare_report(state_); }
  void report(std::span<float> row, std::span<const float> bias) const {
    request_sampler_check(lie_request_sampler_report(state_, row.data(), row.size(),
                                                     bias.data(), bias.size()));
  }
  uint32_t sample(std::span<const float> logits, std::span<const float> bias,
                  std::span<const uint8_t> allowed) {
    ProbabilityStorage entries;
    auto workspace = entries.workspace();
    uint32_t token = 0;
    request_sampler_check(lie_request_sampler_sample(
        state_, logits.data(), logits.size(), bias.data(), bias.size(),
        allowed.empty() ? nullptr : allowed.data(), allowed.size(),
        &workspace, &token));
    return token;
  }
  lie_request_sampler_result sampleCycle(std::span<const float> logits,
      std::span<const float> bias, lie_request_sampler_mask_leaf mask,
      void *mask_context, uint32_t *token) {
    ProbabilityStorage entries;
    auto workspace = entries.workspace();
    return lie_request_sampler_sample_cycle(state_, logits.data(), logits.size(),
        bias.data(), bias.size(), mask, mask_context, &workspace, token);
  }
  lie_request_sampler_result compactCycle(std::span<const float> logits,
      std::span<const uint32_t> ids,
      lie_request_sampler_compact_mask_leaf mask,
      lie_request_sampler_compact_rank_leaf rank, void *context) const {
    return lie_request_sampler_compact_cycle(state_, logits.data(), logits.size(),
        ids.data(), ids.size(), mask, rank, context);
  }
  lie_request_sampler_result distributionCycle(std::span<const float> logits,
      lie_request_sampler_distribution_validate_leaf validate,
      lie_request_sampler_distribution_mask_leaf mask,
      lie_request_sampler_distribution_greedy_leaf greedy,
      lie_request_sampler_distribution_rank_leaf rank, void *context) const {
    return lie_request_sampler_distribution_cycle(state_, logits.data(),
        logits.size(), validate, mask, greedy, rank, context);
  }
  std::pair<uint32_t, bool> verifyProposal(
      std::span<const lie_sampling_probability> target, size_t vocabulary,
      const lie_sampling_proposal_view *proposal) {
    ProbabilityStorage draft, residual;
    auto d = draft.workspace(), r = residual.workspace();
    uint32_t token = 0;
    bool accepted = false;
    request_sampler_check(lie_request_sampler_verify_proposal(
        state_, target.data(), target.size(), vocabulary, proposal,
        &d, &r, &token, &accepted));
    return {token, accepted};
  }
  RequestGrammarState grammar() const noexcept {
    return RequestGrammarState::borrow(lie_request_sampler_grammar(state_));
  }
};
} // namespace lie_gufo
#endif
