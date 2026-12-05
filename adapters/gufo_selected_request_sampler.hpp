// SPDX-License-Identifier: MIT
// Selected Qwen request loan: C17 owns mutable state and decision order.
#ifndef LIE_GUFO_SELECTED_REQUEST_SAMPLER_HPP
#define LIE_GUFO_SELECTED_REQUEST_SAMPLER_HPP

#include "src/core/sampling.hpp"

#if LIE_C17_SAMPLING && LIE_QWEN_Q2_OPTIMIZED
#include "gufo_distribution.hpp"
#include "gufo_grammar.hpp"
#include "gufo_request_sampler.hpp"
#include <exception>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace lie_gufo {

class SelectedRequestSampler {
public:
  using TokenId = gufo::sampling::TokenId;
  using SamplingConfig = gufo::sampling::SamplingConfig;
  using SamplingDistribution = gufo::sampling::SamplingDistribution;

  explicit SelectedRequestSampler(SamplingConfig config = {},
      std::span<const TokenId> initial_history = {},
      bool requires_dense_frontier = false)
      : config_(std::move(config)),
        requires_dense_frontier_(requires_dense_frontier) {
    config_.Validate();
    state_ = OwnedRequestSampler(config_, config_.dry, config_.constraint,
                                 initial_history, initial_rng(config_.seed));
  }
  SelectedRequestSampler(const SelectedRequestSampler&) = default;
  SelectedRequestSampler(SelectedRequestSampler&&) noexcept = default;
  SelectedRequestSampler& operator=(const SelectedRequestSampler& other) {
    if (this != &other) {
      auto next = other.state_;
      config_ = other.config_;
      state_ = std::move(next);
      requires_dense_frontier_ = other.requires_dense_frontier_;
    }
    return *this;
  }
  SelectedRequestSampler& operator=(SelectedRequestSampler&&) noexcept = default;

  const SamplingConfig& config() const noexcept { return config_; }
  bool RequiresDenseFrontier() const noexcept { return requires_dense_frontier_; }
  SelectedRequestSampler WithoutConstraint() const {
    auto copy = *this;
    copy.config_.constraint.reset();
    copy.state_.clearConstraint();
    return copy;
  }
  std::span<const TokenId> history() const noexcept { return state_.tokens(); }
  lie_dry_history_view SamplingObservationDryHistory() const noexcept {
    return lie_dry_history(state_.dry());
  }
  std::span<const gufo::sampling::TokenPenalty> penalties() const noexcept {
    return state_.penalties();
  }
  std::shared_ptr<const std::vector<std::uint8_t>>
  SamplingObservationAllowed() const {
    return config_.constraint ? config_.constraint->Allowed(state_.grammar())
                              : nullptr;
  }
  std::uint64_t rng_state() const noexcept { return state_.draw()->rng; }
  std::uint64_t* mutable_rng_state() noexcept { return &state_.draw()->rng; }
  void SetRngState(std::uint64_t rng) noexcept {
    lie_sampling_draw_set_rng(state_.draw(), rng);
  }
  void CopyDrawStateFrom(const SelectedRequestSampler& other) noexcept {
    lie_sampling_draw_copy(state_.draw(), other.state_.draw());
  }
  struct DrawState {
    std::uint64_t rng;
    std::optional<TokenId> pending;
  };
  DrawState SaveDrawState() const noexcept {
    std::uint32_t token{};
    return {state_.draw()->rng, lie_sampling_draw_peek(state_.draw(), &token)
                                    ? std::optional<TokenId>(token) : std::nullopt};
  }
  void RestoreDrawState(DrawState draw) noexcept {
    lie_sampling_draw_set_rng(state_.draw(), draw.rng);
    if (draw.pending) (void)lie_sampling_draw_defer(state_.draw(), *draw.pending);
  }
  void ResetHistory(std::span<const TokenId> ids) { state_.reset(ids); }
  void Accept(TokenId id) { Accept(std::span<const TokenId>(&id, 1)); }
  void Accept(std::span<const TokenId> ids) { state_.accept(ids); }
  std::uint64_t DiagnosticTag() const noexcept { return state_.diagnosticTag(); }
  bool SetDiagnosticTag(std::uint64_t tag) noexcept {
    return state_.setDiagnosticTag(tag);
  }
  void DeferSample(TokenId id) {
    if (!lie_sampling_draw_defer(state_.draw(), id))
      throw std::logic_error("a sampled token is already pending");
  }

  SamplingDistribution Distribution(std::span<const float> logits) const {
    struct Loan {
      const SelectedRequestSampler* owner;
      std::shared_ptr<const std::vector<std::uint8_t>> allowed;
      SamplingDistribution distribution;
      std::exception_ptr exception;
    } loan{this, {}, {}, {}};
    const auto validate = +[](void* p) -> bool {
      auto& l = *static_cast<Loan*>(p);
      try { l.owner->config_.Validate(); return true; }
      catch (...) { l.exception = std::current_exception(); return false; }
    };
    lie_request_sampler_distribution_mask_leaf mask = nullptr;
    lie_request_sampler_distribution_greedy_leaf greedy = nullptr;
    if (config_.constraint) {
      mask = +[](void* p, const float* row, std::size_t count,
                 const float** prepared) -> bool {
        auto& l = *static_cast<Loan*>(p);
        try {
          l.allowed = l.owner->SamplingObservationAllowed();
          if (count != l.allowed->size()) grammar_check(LIE_GRAMMAR_INVALID);
          *prepared = row;
          return true;
        } catch (...) { l.exception = std::current_exception(); return false; }
      };
      greedy = +[](void* p, const float* row, std::size_t count) -> bool {
        auto& l = *static_cast<Loan*>(p);
        try {
          l.distribution = SamplingDistribution::FromOwned(
              distribution_singleton(l.owner->SampleConstrainedGreedy(
                  std::span(row, count))));
          return true;
        } catch (...) { l.exception = std::current_exception(); return false; }
      };
    }
    const auto rank = +[](void* p, const float* row, std::size_t count,
                          bool was_masked) -> bool {
      auto& l = *static_cast<Loan*>(p);
      try {
        // Keep the vocabulary mask alive while C17 ranks the original logits.
        if (was_masked) l.owner->config_.Validate();
        const std::span<const std::uint8_t> allowed =
            l.allowed ? std::span(*l.allowed) : std::span<const std::uint8_t>{};
        l.distribution = SamplingDistribution::FromOwned(dense_distribution(
            std::span(row, count), l.owner->config_,
            l.owner->state_.penalties(), l.owner->state_.dry(), allowed));
        return true;
      } catch (...) { l.exception = std::current_exception(); return false; }
    };
    const auto result = state_.distributionCycle(logits, validate, mask,
                                                 greedy, rank, &loan);
    if (loan.exception) std::rethrow_exception(loan.exception);
    request_sampler_check(result);
    return std::move(loan.distribution);
  }

  SamplingDistribution Distribution(std::span<const float> logits,
                                    std::span<const TokenId> ids) const {
    struct Loan {
      const SelectedRequestSampler* owner;
      std::vector<float> masked;
      SamplingDistribution distribution;
      std::exception_ptr exception;
    } loan{this, {}, {}, {}};
    lie_request_sampler_compact_mask_leaf mask = nullptr;
    if (config_.constraint) {
      mask = +[](void* p, const float* row, std::size_t count,
                 const TokenId* ids, std::size_t id_count,
                 const float** prepared) -> bool {
        auto& l = *static_cast<Loan*>(p);
        try {
          l.masked = l.owner->ConstrainedLogits(std::span(row, count),
                                                std::span(ids, id_count));
          *prepared = l.masked.data();
          return true;
        } catch (...) { l.exception = std::current_exception(); return false; }
      };
    }
    const auto rank = +[](void* p, const float* row, std::size_t count,
                          const TokenId* ids, std::size_t id_count) -> bool {
      auto& l = *static_cast<Loan*>(p);
      try {
        l.distribution = SamplingDistribution::FromOwned(distribution_ranked(
            std::span(row, count), l.owner->config_,
            l.owner->state_.penalties(), std::span(ids, id_count),
            l.owner->state_.dry()));
        return true;
      } catch (...) { l.exception = std::current_exception(); return false; }
    };
    const auto result = state_.compactCycle(logits, ids, mask, rank, &loan);
    if (loan.exception) std::rethrow_exception(loan.exception);
    request_sampler_check(result);
    return std::move(loan.distribution);
  }

  std::vector<float> ReportingLogits(std::span<const float> logits) const {
    state_.prepareReport();
    auto row = config_.constraint ? ConstrainedLogits(logits)
                                  : std::vector<float>(logits.begin(), logits.end());
    state_.report(std::span<float>(row), std::span<const float>(config_.logit_bias));
    return row;
  }
  TokenId Sample(std::span<const float> logits) {
    config_.Validate();
    struct Loan {
      const SelectedRequestSampler* owner;
      std::shared_ptr<const std::vector<std::uint8_t>> mask;
      std::exception_ptr exception;
    } loan{this, {}, {}};
    lie_request_sampler_mask_leaf mask = nullptr;
    if (config_.constraint) {
      mask = +[](void* p, bool has_pending, std::uint32_t pending,
                 const std::uint8_t** allowed, std::size_t* count) -> bool {
        auto& l = *static_cast<Loan*>(p);
        try {
          l.mask = l.owner->SamplingObservationAllowed();
          if (has_pending) (void)l.mask->at(pending);
          *allowed = l.mask->data();
          *count = l.mask->size();
          return true;
        } catch (...) { l.exception = std::current_exception(); return false; }
      };
    }
    TokenId token{};
    const auto result = state_.sampleCycle(logits,
        std::span<const float>(config_.logit_bias), mask, &loan, &token);
    if (loan.exception) std::rethrow_exception(loan.exception);
    request_sampler_check(result);
    return token;
  }
  std::pair<TokenId, bool> VerifyProposal(std::span<const float> logits,
                                          const lie_sampling_proposal_view* proposal) {
    const auto target = Distribution(logits);
    return state_.verifyProposal(target.entries(), logits.size(), proposal);
  }
  double Uniform() { return lie_sampling_uniform(mutable_rng_state()); }

private:
  static std::uint64_t initial_rng(std::int64_t seed) {
    if (seed >= 0) return static_cast<std::uint64_t>(seed);
    std::random_device random_device;
    return (static_cast<std::uint64_t>(random_device()) << 32U) ^
           static_cast<std::uint64_t>(random_device());
  }
  std::vector<float> ConstrainedLogits(std::span<const float> logits,
                                       std::span<const TokenId> ids = {}) const {
    const auto mask = config_.constraint->Allowed(state_.grammar());
    return grammar_mask(logits, ids, *mask);
  }
  TokenId SampleConstrainedGreedy(std::span<const float> logits) const {
    const auto mask = config_.constraint->Allowed(state_.grammar());
    if (logits.size() != mask->size())
      throw std::invalid_argument("JSON constraint vocabulary differs from logits");
    return dense_greedy(logits, config_, state_.penalties(), *mask, state_.dry());
  }

  SamplingConfig config_;
  OwnedRequestSampler state_;
  bool requires_dense_frontier_;
};

} // namespace lie_gufo
#endif // selected C17/Q2 path

namespace gufo::models::qwen38_flash_next {
#if LIE_C17_SAMPLING && LIE_QWEN_Q2_OPTIMIZED
using RequestSampler = lie_gufo::SelectedRequestSampler;
#else
using RequestSampler = gufo::sampling::SamplerState;
#endif
} // namespace gufo::models::qwen38_flash_next

#endif // LIE_GUFO_SELECTED_REQUEST_SAMPLER_HPP
