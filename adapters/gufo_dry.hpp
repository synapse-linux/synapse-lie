// SPDX-License-Identifier: MIT
// Transitional ownership/exception projection. DRY itself is C17, per sequence.
#ifndef LIE_GUFO_DRY_HPP
#define LIE_GUFO_DRY_HPP
#include "lie/dry.h"
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>
namespace lie_gufo {
inline void dry_check(lie_dry_status rc) {
  if (rc==LIE_DRY_OK) return;
  if (rc==LIE_DRY_RESOURCE) throw std::bad_alloc();
  throw std::invalid_argument("invalid C17 DRY options, history or vocabulary");
}
struct DryConfig {
  lie_dry_options options{};
  uint32_t vocabulary{};
  std::shared_ptr<const std::vector<lie_dry_breaker>> breakers;
};
class OwnedDry {
  lie_dry_state *state_{};
public:
  OwnedDry()=default;
  explicit OwnedDry(const std::shared_ptr<const DryConfig> &c) {
    if (c) {
      if (!c->breakers) throw std::invalid_argument("DRY breakers missing");
      dry_check(lie_dry_create(&c->options,c->vocabulary,c->breakers->data(),
                               c->breakers->size(),32u*1024u*1024u,&state_));
    }
  }
  ~OwnedDry() {lie_dry_destroy(state_);}
  OwnedDry(const OwnedDry &s) {dry_check(lie_dry_clone(s.state_,&state_));}
  OwnedDry &operator=(const OwnedDry &s) {
    if (this!=&s) {OwnedDry next(s);std::swap(state_,next.state_);}
    return *this;
  }
  OwnedDry(OwnedDry &&s) noexcept :state_(std::exchange(s.state_,nullptr)) {}
  OwnedDry &operator=(OwnedDry &&s) noexcept {
    if (this!=&s) {lie_dry_destroy(state_);state_=std::exchange(s.state_,nullptr);}
    return *this;
  }
  void check(std::span<const uint32_t> ids) const {
    if (!state_) return;
    const auto vocab=lie_dry_vocabulary(state_);
    for (auto id:ids) if (id>=vocab) dry_check(LIE_DRY_INVALID);
  }
  void reset(std::span<const uint32_t> ids) {if (state_) dry_check(lie_dry_reset(state_,ids.data(),ids.size()));}
  void accept(std::span<const uint32_t> ids) {if (state_) dry_check(lie_dry_accept(state_,ids.data(),ids.size()));}
  lie_dry_state *get() const noexcept {return state_;}
  void prepare() const noexcept {lie_dry_prepare(state_);}
};
}
#endif
