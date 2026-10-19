// SPDX-License-Identifier: MIT
#include "lie/qwen_recurrent.h"
#include "lie/gguf.h"
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <utility>

#define CHECK(x) do { if (!(x)) { \
  std::fprintf(stderr, "GDN host route mismatch at %d: %s\n", __LINE__, #x); \
  return 1; \
} } while (0)

int main() {
  unsigned cases = 0;
  for (std::uint32_t rows : {1u, 7u, 8u, 1023u, 1024u, 2048u, 4096u,
                             8192u, 8193u})
    for (std::uint32_t max_batch : {1u, 1023u, 2048u, 8192u})
      for (std::uint32_t type : {LIE_GGUF_Q8_0, LIE_GGUF_Q4_K, LIE_GGUF_F16})
        for (auto shape : {std::pair{2560u, 6144u}, std::pair{2560u, 4096u},
                           std::pair{3072u, 6144u}})
          for (unsigned bits = 0; bits < 32; ++bits) {
            const auto bit = [bits](unsigned i) { return (bits & (1u << i)) != 0; };
            const lie_qwen_gdn_host_request r{bit(0), bit(1), bit(2), bit(3),
                rows, max_batch, type, shape.first, shape.second, bit(4)};
            const auto got = lie_qwen_gdn_host_route_make(r);
            // Exact predicates from the selected original LinearAttention.
            const bool probe = r.has_ssm_in && !r.projections_ready &&
                !r.speculative && rows >= 1024 && rows <= max_batch;
            const bool tiled = r.matrix_rows && type == LIE_GGUF_Q8_0 &&
                rows <= max_batch;
            const bool half = tiled && shape.first == 2560 &&
                shape.second == 6144;
            const bool row_split = r.matrix_rows && !r.speculative;
            const auto output = !r.project_output ? LIE_QWEN_GDN_OUTPUT_SKIP :
                half ? LIE_QWEN_GDN_OUTPUT_HALF :
                tiled ? LIE_QWEN_GDN_OUTPUT_Q8 : LIE_QWEN_GDN_OUTPUT_DENSE;
            CHECK(got.probe_convolved_f16 == probe);
            CHECK(got.tiled == tiled && got.half_output == half);
            CHECK(got.row_split == row_split && got.output == output);
            ++cases;
          }
  std::printf("GDN host route matched %u original predicate cases; no GPU execution\n",
              cases);
  return 0;
}
