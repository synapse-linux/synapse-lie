// SPDX-License-Identifier: MIT
// Scoped projection of an actually selected target EOS; no logits or sampling.
#ifndef LIE_GUFO_TERMINAL_OBSERVER_HPP
#define LIE_GUFO_TERMINAL_OBSERVER_HPP
#include <cstddef>
#include <cstdint>
namespace lie_gufo {
struct TerminalSlot {
  const void *session;
  std::int32_t *token;
};
inline thread_local const TerminalSlot *terminal_slots = nullptr;
inline thread_local std::size_t terminal_count = 0;
class TerminalScope {
  const TerminalSlot *previous_;
  std::size_t count_;

public:
  TerminalScope(const TerminalSlot *slots, std::size_t count) noexcept
      : previous_(terminal_slots), count_(terminal_count) {
    for (std::size_t i = 0; i < count; ++i)
      *slots[i].token = -1;
    terminal_slots = slots;
    terminal_count = count;
  }
  ~TerminalScope() {
    terminal_slots = previous_;
    terminal_count = count_;
  }
  TerminalScope(const TerminalScope &) = delete;
  TerminalScope &operator=(const TerminalScope &) = delete;
};
inline void observe_terminal(const void *session, std::int32_t token) noexcept {
  for (std::size_t i = 0; i < terminal_count; ++i)
    if (terminal_slots[i].session == session) {
      *terminal_slots[i].token = token;
      return;
    }
}
} // namespace lie_gufo
#endif
