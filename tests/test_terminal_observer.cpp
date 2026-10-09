// SPDX-License-Identifier: MIT
// CPU-only scope/isolation contract; no GPU or model tokens.
#include "gufo_terminal_observer.hpp"
#include <cassert>
int main() {
  int a = 0, b = 0;
  int32_t x = 10, y = 11;
  lie_gufo::TerminalSlot slots[] = {{&a, &x}, {&b, &y}};
  {
    lie_gufo::TerminalScope scope(slots, 2);
    assert(x == -1 && y == -1);
    lie_gufo::observe_terminal(&b, 42);
    assert(x == -1 && y == 42);
    int32_t nested = 0;
    lie_gufo::TerminalSlot row = {&a, &nested};
    {
      lie_gufo::TerminalScope inner(&row, 1);
      lie_gufo::observe_terminal(&a, 77);
      assert(nested == 77 && x == -1);
    }
    lie_gufo::observe_terminal(&a, 9);
    assert(x == 9 && y == 42);
  }
  lie_gufo::observe_terminal(&a, 88);
  assert(x == 9 && !lie_gufo::terminal_slots && !lie_gufo::terminal_count);
}
