// SPDX-License-Identifier: MIT
#include "lie/qwen_attention.h"
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <limits>

#define CHECK(x) do { if (!(x)) { \
  std::fprintf(stderr, "Sparse admission mismatch at %d: %s\n", __LINE__, #x); \
  return 1; \
} } while (0)

int main() {
  unsigned cases = 0;
  for (std::uint32_t pos : {0u, 1u, 511u, 512u, 65535u,
                            std::numeric_limits<std::uint32_t>::max()})
    for (std::uint32_t rows : {0u, 1u, 8u, 32u, 2048u})
      for (std::uint32_t ratio : {0u, 1u, 4u, 128u})
        for (std::uint32_t budget : {0u, 512u, 2048u,
                                     std::numeric_limits<std::uint32_t>::max()}) {
          // Frozen caller arithmetic: AR/MTP add two uint32_t values, while
          // batch promotes the token count to size_t before addition.
          const std::uint32_t direct_end = pos + rows;
          const std::uint64_t batch_end =
              static_cast<std::uint64_t>(pos) + rows;
          CHECK(lie_qwen_attention_sparse_admit(
                    direct_end, ratio, budget, LIE_QWEN_ATTENTION_TRUNK) ==
                (ratio > 0 && direct_end > budget));
          CHECK(lie_qwen_attention_sparse_admit(
                    batch_end, ratio, budget, LIE_QWEN_ATTENTION_TRUNK) ==
                (ratio > 0 && batch_end > budget));
          CHECK(lie_qwen_attention_sparse_admit(
                    direct_end, ratio, budget, LIE_QWEN_ATTENTION_DRAFT) ==
                (direct_end > budget));
          // The batch draft branch also adds two uint32_t values before
          // passing its result to the same unguarded draft admission.
          const std::uint32_t batch_draft_end = pos + rows;
          CHECK(lie_qwen_attention_sparse_admit(
                    batch_draft_end, ratio, budget, LIE_QWEN_ATTENTION_DRAFT) ==
                (batch_draft_end > budget));
          ++cases;
        }
  std::printf("Sparse trunk/batch/draft admission matched %u original cases; no GPU execution\n",
              cases);
  return 0;
}
