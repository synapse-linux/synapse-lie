// SPDX-License-Identifier: MIT
#include "lie/qwen_mtp_batch.h"
#include "src/models/qwen38_flash_next/mtp_policy.hpp"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

using gufo::models::qwen38_flash_next::MtpBatchController;
using gufo::models::qwen38_flash_next::MtpLengthController;

static float expected(const void* controller, std::uint32_t width) noexcept {
  return static_cast<const MtpLengthController*>(controller)->ExpectedTokens(width);
}
static std::uint32_t step(std::uint32_t& state) noexcept {
  state = state * 1664525U + 1013904223U;
  return state;
}
int main() {
  constexpr std::array<std::uint32_t, 9> contexts{
      0, 4095, 4096, 4097, 8192, 32768, 32769, 131072, 262144};
  MtpBatchController reference;
  lie_qwen_mtp_batch owned{};
#ifdef LIE_TEST_MTP_CACHED_VECTOR
  owned.policy=LIE_QWEN_MTP_POLICY_CACHED_VECTOR;
#endif
  std::vector<MtpLengthController> lengths;
  lengths.reserve(8);
  for (unsigned i = 0; i < 8; ++i) lengths.emplace_back(7, i + 1);
  std::uint32_t random = 0x31de5ac2U;
  std::size_t comparisons = 0;
  for (const auto context : contexts) {
    for (std::size_t concurrency = 1; concurrency <= 8; ++concurrency) {
      for (unsigned cycle = 0; cycle < 96; ++cycle) {
#ifdef LIE_TEST_MTP_CACHED_VECTOR
        if(cycle%23==17) {
          reference.SkipCycle();
          lie_qwen_mtp_batch_skip_cycle(&owned);
          assert(owned.last_concurrency==0 && owned.stable_cycles==0);
        }
#endif
        std::array<MtpBatchController::Row, 8> original_rows{};
        std::array<lie_qwen_mtp_batch_row, 8> owned_rows{};
        for (std::size_t i = 0; i < concurrency; ++i) {
          const auto budget = cycle % 19 == 0 ? 0U : 1U + step(random) % 9U;
          original_rows[i] = {&lengths[i], budget};
          owned_rows[i] = {&lengths[i], budget, lengths[i].State().probe_depth};
        }
        const auto old_width = reference.Choose(
            {original_rows.data(), concurrency}, context);
        const auto new_width = lie_qwen_mtp_batch_choose(
            &owned, owned_rows.data(), concurrency, context, expected);
        assert(old_width == new_width);
        ++comparisons;
        const float ms = 17.0F + static_cast<float>(concurrency * 11) +
                         static_cast<float>((step(random) % 371) * 0.25F);
        const auto measured_width = cycle % 13 == 0
            ? static_cast<std::uint32_t>(step(random) % 8U) : old_width;
        reference.Observe(concurrency, context, measured_width, ms);
        lie_qwen_mtp_batch_observe(&owned, concurrency, context,
                                   measured_width, ms);
        for (std::size_t i = 0; i < concurrency; ++i) {
          if (cycle % 5 == 0) {
            const auto drafted = 1U + step(random) % 7U;
            lengths[i].Observe(step(random) % (drafted + 1U), drafted,
                               context);
          } else if (cycle % 3 == 0) {
            lengths[i].ObserveArToken();
          }
        }
      }
    }
  }
  assert(lie_qwen_mtp_batch_choose(nullptr, nullptr, 0, 0, expected) == 0);
  assert(lie_qwen_mtp_batch_choose(&owned, nullptr, 1, 0, expected) == 0);
  assert(lie_qwen_mtp_batch_choose(&owned, nullptr, 9, 0, expected) == 0);
  lie_qwen_mtp_batch_observe(&owned, 0, 0, 0, 1.0F);
  lie_qwen_mtp_batch_observe(&owned, 9, 0, 0, 1.0F);
  lie_qwen_mtp_batch_observe(&owned, 1, 0, 8, 1.0F);
  std::printf("Original versus C17 Qwen MTP physical-batch policy: %zu decisions matched. CPU only.\n",
              comparisons);
}
