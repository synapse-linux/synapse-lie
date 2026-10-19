// SPDX-License-Identifier: MIT
#include "lie/qwen_mtp_length.h"
#include "src/models/qwen38_flash_next/mtp_policy.hpp"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

using gufo::models::qwen38_flash_next::MtpLengthController;
using gufo::models::qwen38_flash_next::MtpLengthState;
static_assert(sizeof(MtpLengthState) == sizeof(lie_qwen_mtp_length_state));

static std::uint32_t next(std::uint32_t& x) noexcept {
  x = x * 1664525U + 1013904223U;
  return x;
}
static void equal_state(const MtpLengthController& old,
                        const lie_qwen_mtp_length& now) {
  const auto previous = old.State();
  assert(std::memcmp(&previous, &now.state, sizeof(previous)) == 0);
}
int main() {
  constexpr std::array<std::uint32_t, 8> contexts{
      0, 4095, 4096, 4097, 32768, 32769, 131072, 262144};
  std::uint32_t random = 0x782ae6c1U;
  std::size_t decisions = 0;
  for (unsigned limit = 0; limit <= 9; ++limit) {
    for (unsigned concurrency = 0; concurrency <= 9; ++concurrency) {
      MtpLengthController old(limit, concurrency);
      lie_qwen_mtp_length now{};
      lie_qwen_mtp_length_init(&now, limit, concurrency);
      equal_state(old, now);
      for (unsigned cycle = 0; cycle < 68; ++cycle) {
        const auto context = contexts[next(random) % contexts.size()];
        for (unsigned budget = 0; budget <= 10; ++budget) {
          assert(old.Choose(budget, context) ==
                 lie_qwen_mtp_length_choose(&now, budget, context));
          ++decisions;
        }
        for (unsigned width = 0; width <= 9; ++width) {
          const float a = old.ExpectedTokens(width);
          const float b = lie_qwen_mtp_length_expected(&now, width);
          assert(std::memcmp(&a, &b, sizeof(float)) == 0);
        }
        if (cycle % 7 == 0) {
          old.ObserveArToken();
          lie_qwen_mtp_length_observe_ar_token(&now);
        } else {
          const auto drafted = next(random) % 11;
          const auto accepted = next(random) % 14;
          old.Observe(accepted, drafted, context);
          lie_qwen_mtp_length_observe(&now, accepted, drafted, context);
        }
        equal_state(old, now);
        if (cycle % 11 == 0) {
          const auto snapshot = old.State();
          lie_qwen_mtp_length_state restored{};
          std::memcpy(&restored, &snapshot, sizeof(restored));
          assert(old.Restore(snapshot) ==
                 lie_qwen_mtp_length_restore(&now, &restored));
          equal_state(old, now);
        }
      }
      auto invalid = old.State();
      invalid.successes[0] = std::numeric_limits<float>::quiet_NaN();
      lie_qwen_mtp_length_state invalid_c{};
      std::memcpy(&invalid_c, &invalid, sizeof(invalid_c));
      assert(!old.Restore(invalid));
      assert(!lie_qwen_mtp_length_restore(&now, &invalid_c));
      equal_state(old, now);
      old.Reset();
      lie_qwen_mtp_length_reset(&now);
      equal_state(old, now);
    }
  }
  std::printf("Original versus C17 Qwen per-session MTP policy: %zu choices and exact snapshot-state bytes matched. CPU only.\n",
              decisions);
}
