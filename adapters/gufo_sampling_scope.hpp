// SPDX-License-Identifier: MIT
// Integer correlation loans survive sampler clones without retaining a scope.
#ifndef LIE_GUFO_SAMPLING_SCOPE_HPP
#define LIE_GUFO_SAMPLING_SCOPE_HPP
#include "lie/sampling_observer.h"
#include <array>
#include <atomic>
#include <cstdint>
#include <limits>
#include <span>

namespace lie_gufo {
class ScopedSamplingObservation;
inline thread_local const lie_sampling_observer *sampling_observer = nullptr;
inline thread_local bool sampling_observer_callback = false;
inline thread_local ScopedSamplingObservation *scoped_sampling_observer = nullptr;
inline bool sampling_observation_active() noexcept {
  return sampling_observer || scoped_sampling_observer;
}
template<class Sampler> lie_dry_history_view sampling_diagnostic_dry_history(
    const Sampler &s) noexcept {
  if constexpr (requires { s.SamplingObservationDryHistory(); })
    return s.SamplingObservationDryHistory();
  return {};
}
template<class Sampler> std::uint64_t sampling_diagnostic_tag(const Sampler &s) noexcept {
  if constexpr (requires { s.DiagnosticTag(); }) return s.DiagnosticTag();
  return 0;
}
template<class Sampler> bool set_sampling_diagnostic_tag(Sampler &s,
                                                       std::uint64_t tag) noexcept {
  if constexpr (requires { s.SetDiagnosticTag(tag); }) return s.SetDiagnosticTag(tag);
  return false;
}

class ScopedSamplingObservation {
public:
  template<class Sampler, std::size_t Extent>
  ScopedSamplingObservation(const lie_sampling_scope_observer &observer,
                            std::span<Sampler *, Extent> roots) noexcept {
    if (sampling_observation_active() || sampling_observer_callback || roots.empty() ||
        roots.size() > roots_.size() || observer.abi_version != LIE_SAMPLING_SCOPE_ABI ||
        observer.struct_bytes != sizeof(observer) || !observer.observe || !observer.missed)
      return;
    for (std::size_t i = 0; i < roots.size(); ++i) {
      if (!roots[i]) return;
      for (std::size_t j = 0; j < i; ++j) if (roots[j] == roots[i]) return;
    }
    if constexpr (!requires(Sampler &s) { s.DiagnosticTag(); s.SetDiagnosticTag(0); }) {
      status_ = LIE_UNSUPPORTED;
      return;
    }
    std::uint64_t first = next_tag_.load(std::memory_order_relaxed);
    do {
      if (first > std::numeric_limits<std::uint64_t>::max() - roots.size()) {
        status_ = LIE_RESOURCE_LIMIT;
        return;
      }
    } while (!next_tag_.compare_exchange_weak(first, first + roots.size(),
                                              std::memory_order_relaxed));
    observer_ = observer;
    restore_ = +[](void *root, std::uint64_t tag) noexcept {
      (void)set_sampling_diagnostic_tag(*static_cast<Sampler *>(root), tag);
    };
    for (std::size_t i = 0; i < roots.size(); ++i) {
      roots_[i] = roots[i];
      previous_[i] = sampling_diagnostic_tag(*roots[i]);
      tags_[i] = first + i;
      if (!set_sampling_diagnostic_tag(*roots[i], tags_[i])) {
        while (installed_) { --installed_; restore_(roots_[installed_], previous_[installed_]); }
        return;
      }
      ++installed_;
    }
    info_.rows = static_cast<std::uint32_t>(roots.size());
    status_ = LIE_OK;
    scoped_sampling_observer = this;
  }
  ~ScopedSamplingObservation() {
    if (status_ != LIE_OK) return;
    while (installed_) { --installed_; restore_(roots_[installed_], previous_[installed_]); }
    scoped_sampling_observer = nullptr;
  }
  ScopedSamplingObservation(const ScopedSamplingObservation &) = delete;
  ScopedSamplingObservation &operator=(const ScopedSamplingObservation &) = delete;
  lie_status status() const noexcept { return status_; }
  lie_sampling_scope_info info() const noexcept { return info_; }
  bool row(std::uint64_t tag, std::size_t *out) const noexcept {
    for (std::size_t i = 0; tag && i < info_.rows; ++i)
      if (tags_[i] == tag) { *out = i; return true; }
    return false;
  }
  void publish(std::size_t row, const lie_sampling_observation *event,
                const lie_sampling_scope_controls *controls) {
    try { observer_.observe(observer_.context, row, event, controls); }
    catch (...) { info_.capture_failed = 1; throw; }
    if (info_.observed_events != UINT64_MAX) ++info_.observed_events;
    else info_.capture_failed = 1;
  }
  void missed(std::size_t row, lie_status reason) noexcept {
    info_.capture_failed = 1;
    if (info_.missed_events != UINT64_MAX) ++info_.missed_events;
    const bool prior = sampling_observer_callback;
    sampling_observer_callback = true;
    try { observer_.missed(observer_.context, row, reason); }
    catch (...) {} // A broken diagnostic callback cannot veto numerical work.
    sampling_observer_callback = prior;
  }
private:
  inline static std::atomic<std::uint64_t> next_tag_{1};
  lie_status status_ = LIE_INVALID;
  lie_sampling_scope_observer observer_{};
  lie_sampling_scope_info info_{LIE_SAMPLING_SCOPE_ABI, sizeof(info_), 0, 0, 0, 0};
  std::array<void *, LIE_DECODE_MAX_ROWS> roots_{};
  std::array<std::uint64_t, LIE_DECODE_MAX_ROWS> previous_{}, tags_{};
  void (*restore_)(void *, std::uint64_t) noexcept = nullptr;
  std::size_t installed_ = 0;
};
} // namespace lie_gufo
#endif
