// SPDX-License-Identifier: MIT
#include "lie/qwen_mtp_length.h"
#include "src/models/qwen38_flash_next/mtp_policy.hpp"
#include <array>
#include <bit>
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
  {
    lie_qwen_mtp_length length{};
    lie_qwen_mtp_length_init(&length, 2, 8);
    lie_qwen_mtp_length_set_ds4_cycle(&length, true);
    assert(!lie_qwen_mtp_length_batch_seeded(&length));
    lie_qwen_mtp_length_observe_ar_token(&length);
    assert(lie_qwen_mtp_length_batch_seeded(&length));
    lie_qwen_mtp_length_set_ds4_cycle(&length, false);
    assert(lie_qwen_mtp_length_batch_seeded(&length));
    lie_qwen_mtp_length_invalidate_ds4_draft(&length);
    assert(!lie_qwen_mtp_length_batch_seeded(&length));
    lie_qwen_mtp_length_observe(&length, 1, 1, 2048);
    assert(lie_qwen_mtp_length_batch_seeded(&length));
    assert(lie_qwen_mtp_length_restore(&length, &length.state));
    assert(!lie_qwen_mtp_length_batch_seeded(&length));
    lie_qwen_mtp_length_observe_ar_token(&length);
    lie_qwen_mtp_length_reset(&length);
    assert(!lie_qwen_mtp_length_batch_seeded(&length));
  }
  {
    lie_qwen_mtp_length ds4{};
    lie_qwen_mtp_length_init(&ds4, 2, 1);
    lie_qwen_mtp_length_set_ds4_cycle(&ds4, true);
    assert(lie_qwen_mtp_length_choose(&ds4, 2, 2048) == 0);
    std::int32_t pending_parent = -1;
    lie_qwen_mtp_length_set_ds4_pending(&ds4, 2048, 42);
    assert(lie_qwen_mtp_length_get_ds4_pending(&ds4, 2048,
                                               &pending_parent));
    assert(pending_parent == 42);
    assert(!lie_qwen_mtp_length_get_ds4_pending(&ds4, 2049,
                                                &pending_parent));
    lie_qwen_mtp_length_clear_ds4_pending(&ds4);
    assert(!lie_qwen_mtp_length_get_ds4_pending(&ds4, 2048,
                                                &pending_parent));
    lie_qwen_mtp_length_observe_ar_token(&ds4);
    assert(lie_qwen_mtp_length_choose(&ds4, 2, 2048) == 1);
    lie_qwen_mtp_length_set_ds4_depth(&ds4, 3);
    assert(lie_qwen_mtp_length_choose(&ds4, 2, 2048) == 2);
    assert(lie_qwen_mtp_length_choose(&ds4, 1, 2048) == 1);
    lie_qwen_mtp_length_set_ds4_depth(&ds4, 2);
    assert(lie_qwen_mtp_length_choose(&ds4, 2, 2048) == 1);
    lie_qwen_mtp_length_set_ds4_depth(&ds4, 0);
    lie_qwen_mtp_length_invalidate_ds4_draft(&ds4);
    assert(lie_qwen_mtp_length_choose(&ds4, 2, 2048) == 0);
    lie_qwen_mtp_length_observe_ar_token(&ds4);
    for (unsigned i = 0; i < 8; ++i)
      lie_qwen_mtp_length_observe(&ds4, 1, 1, 2048);
    assert(lie_qwen_mtp_length_choose(&ds4, 2, 2048) == 2);
    const auto packed = lie_qwen_mtp_length_export_ds4_state(&ds4);
    lie_qwen_mtp_length_set_ds4_pending(&ds4, 2050, 43);
    assert(lie_qwen_mtp_length_import_ds4_state(&ds4, packed));
    assert(!lie_qwen_mtp_length_get_ds4_pending(&ds4, 2050,
                                                &pending_parent));
    lie_qwen_mtp_length_set_ds4_pending(&ds4, 2051, 44);
    assert(lie_qwen_mtp_length_import_ds4_state(&ds4, 0));
    assert(!lie_qwen_mtp_length_get_ds4_pending(&ds4, 2051,
                                                &pending_parent));
    assert(lie_qwen_mtp_length_import_ds4_state(&ds4, packed));
    lie_qwen_mtp_length copied{};
    lie_qwen_mtp_length_init(&copied, 2, 1);
    lie_qwen_mtp_length_set_ds4_cycle(&copied, true);
    assert(lie_qwen_mtp_length_import_ds4_state(&copied, packed));
    assert(lie_qwen_mtp_length_choose(&copied, 2, 2048) == 2);
    assert(!lie_qwen_mtp_length_import_ds4_state(&copied, 0xD4000001U));
    assert(lie_qwen_mtp_length_export_ds4_state(&copied) == packed);
    lie_qwen_mtp_length_observe(&ds4, 1, 2, 2048);
    assert(lie_qwen_mtp_length_choose(&ds4, 2, 2048) == 2);
    lie_qwen_mtp_length_observe(&ds4, 1, 2, 2048);
    assert(lie_qwen_mtp_length_choose(&ds4, 2, 2048) == 1);
    for (unsigned i = 0; i < 3; ++i)
      lie_qwen_mtp_length_observe(&ds4, 0, 1, 2048);
    assert(lie_qwen_mtp_length_choose(&ds4, 2, 2048) == 1);
    assert(lie_qwen_mtp_length_restore(&ds4, &ds4.state));
    assert(lie_qwen_mtp_length_choose(&ds4, 2, 2048) == 0);
    lie_qwen_mtp_length_observe_ar_token(&ds4);
    assert(lie_qwen_mtp_length_choose(&ds4, 2, 2048) == 1);
  }
  {
    lie_qwen_mtp_length exact{};
    lie_qwen_mtp_length_init(&exact, 1, 1);
    lie_qwen_mtp_length_set_exact_serial(&exact, true);
    assert(lie_qwen_mtp_length_choose(&exact, 1, 2048) == 1);
    lie_qwen_mtp_length_observe(&exact, 0, 1, 2048);
    assert(exact.state.retry_tokens == 128);
    for (unsigned i = 0; i < 127; ++i) {
      assert(lie_qwen_mtp_length_choose(&exact, 1, 2048) == 0);
      lie_qwen_mtp_length_observe_ar_token(&exact);
    }
    assert(lie_qwen_mtp_length_choose(&exact, 1, 2048) == 0);
    lie_qwen_mtp_length_observe_ar_token(&exact);
    assert(lie_qwen_mtp_length_choose(&exact, 1, 2048) == 1);
    assert(lie_qwen_mtp_length_restore(&exact, &exact.state));
  }
  {
    lie_qwen_mtp_length depth{};
    lie_qwen_mtp_length_init(&depth, 2, 8);
    assert(!lie_qwen_mtp_length_batch_second_draft(nullptr));
    assert(!lie_qwen_mtp_length_batch_second_draft(&depth));
    for (unsigned i = 0; i < 6; ++i)
      lie_qwen_mtp_length_observe(&depth, 1, 1, 8192);
    assert(lie_qwen_mtp_length_batch_second_draft(&depth));
    std::array<lie_qwen_mtp_batch_depth_row, 8> rows{};
    const auto accepted_state = depth.state;
    const auto limit = std::uint32_t{1} << rows.size();
    for (std::uint32_t mask = 0; mask < limit; ++mask) {
      for (std::size_t i = 0; i < rows.size(); ++i)
        rows[i] = {&depth, (mask & (std::uint32_t{1} << i)) ? 3U : 2U};
      assert(lie_qwen_mtp_length_batch_second_draft_mask(rows.data(), rows.size(), false) == mask);
      assert(lie_qwen_mtp_length_batch_second_draft_mask(rows.data(), rows.size(), true) ==
             (std::popcount(mask) >= 6 ? mask : 0U));
    }
    rows[0].length = nullptr;
    rows[7].max_tokens = 1;
    assert(lie_qwen_mtp_length_batch_second_draft_mask(rows.data(), rows.size(), true) == 0x7eU);
    assert(lie_qwen_mtp_length_batch_second_draft_mask(rows.data(), rows.size() - 1, true) == 0U);
    assert(lie_qwen_mtp_length_batch_second_draft_mask(rows.data(), rows.size() + 1, false) == 0U);
    assert(lie_qwen_mtp_length_batch_second_draft_mask(nullptr, rows.size(), true) == 0U);
    assert(std::memcmp(&depth.state, &accepted_state, sizeof(accepted_state)) == 0);
    lie_qwen_mtp_length_observe(&depth, 1, 2, 8192);
    assert(!lie_qwen_mtp_length_batch_second_draft(&depth));
    for (unsigned i = 0; i < 4; ++i)
      lie_qwen_mtp_length_observe(&depth, 2, 2, 8192);
    assert(lie_qwen_mtp_length_batch_second_draft(&depth));
    auto single = depth;
    single.limit = 1;
    assert(!lie_qwen_mtp_length_batch_second_draft(&single));
    auto serial = depth;
    lie_qwen_mtp_length_set_ds4_cycle(&serial, true);
    assert(!lie_qwen_mtp_length_batch_second_draft(&serial));
    lie_qwen_mtp_length_observe(&depth, 0, 1, 8192);
    assert(!lie_qwen_mtp_length_batch_second_draft(&depth));
    lie_qwen_mtp_length_reset(&depth);
    assert(!lie_qwen_mtp_length_batch_second_draft(&depth));
  }
  constexpr std::array<std::uint32_t, 8> contexts{
      0, 4095, 4096, 4097, 32768, 32769, 131072, 262144};
  std::uint32_t random = 0x782ae6c1U;
  std::size_t decisions = 0;
  for (unsigned limit = 0; limit <= 9; ++limit) {
    for (unsigned concurrency = 0; concurrency <= 9; ++concurrency) {
      MtpLengthController old(limit, concurrency);
      lie_qwen_mtp_length now{};
      lie_qwen_mtp_length_init(&now, limit, concurrency);
#ifdef LIE_TEST_MTP_CACHED_VECTOR
      now.policy=LIE_QWEN_MTP_POLICY_CACHED_VECTOR;
#endif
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
