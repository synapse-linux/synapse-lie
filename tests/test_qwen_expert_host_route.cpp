// SPDX-License-Identifier: MIT
#include "lie/qwen_moe_vector.h"
#include "lie/gguf.h"
#include <cstdio>
#include <initializer_list>

#define CHECK(x) do { if (!(x)) { \
  std::fprintf(stderr, "Expert route mismatch at %d: %s\n", __LINE__, #x); \
  return 1; \
} } while (0)

static lie_qwen_experts_route old_experts(const lie_qwen_experts_request& r) {
  const bool tiled = (r.prefill || r.rows > 4 * 8) &&
                     (r.prefill || r.tokens > 8);
  if (!tiled && !r.prefill && r.tokens == 1 && r.rows == 10 &&
      r.used == 1 && r.weight.storage_type == LIE_GGUF_Q2_K &&
      r.weight.m == 2560 && r.weight.k == 768 && r.expert_ff == 640 &&
      r.weight.experts == 512) return LIE_QWEN_EXPERTS_FIXED_Q2_DOWN;
  return tiled ? LIE_QWEN_EXPERTS_TILED : LIE_QWEN_EXPERTS_VECTOR;
}

static lie_qwen_gated_experts_route old_gated(
    const lie_qwen_gated_experts_request& r) {
  const bool same = r.gate.storage_type == r.up.storage_type &&
                    r.gate.m == r.up.m && r.gate.k == r.up.k &&
                    r.gate.experts == r.up.experts;
  const auto type = r.gate.storage_type;
  if (!(r.prefill || r.tokens > 8) && r.used <= 32 && same &&
      (type == LIE_GGUF_Q4_K || type == LIE_GGUF_Q5_K ||
       type == LIE_GGUF_Q8_0 || type == LIE_GGUF_IQ2_XXS))
    return LIE_QWEN_GATED_EXPERTS_DIRECT_VECTOR;
  if (!(r.prefill || r.tokens > 32) && same)
    return LIE_QWEN_GATED_EXPERTS_VECTOR_PAIR;
  if (same && type == LIE_GGUF_IQ2_XXS)
    return LIE_QWEN_GATED_EXPERTS_IQ2_PAIR;
  if (same && type == LIE_GGUF_Q4_K)
    return LIE_QWEN_GATED_EXPERTS_Q4_PAIR;
  return LIE_QWEN_GATED_EXPERTS_GENERIC;
}

int main() {
  CHECK(lie_qwen_experts_route_select(nullptr) == LIE_QWEN_EXPERTS_VECTOR);
  CHECK(lie_qwen_gated_experts_route_select(nullptr) ==
        LIE_QWEN_GATED_EXPERTS_GENERIC);
  unsigned cases = 0;
  for (unsigned tokens : {1u, 8u, 9u, 32u, 33u, 64u})
    for (unsigned rows : {1u, 10u, 32u, 33u, 80u})
      for (unsigned used : {1u, 8u, 32u, 33u})
        for (unsigned type : {LIE_GGUF_Q2_K, LIE_GGUF_Q8_0})
          for (bool prefill : {false, true}) {
            lie_qwen_experts_request r{{type, 768, 2560, 512},
                                       rows, used, tokens, 640, prefill};
            CHECK(lie_qwen_experts_route_select(&r) == old_experts(r));
            r.weight.k = 640;
            CHECK(lie_qwen_experts_route_select(&r) == old_experts(r));
            r.weight.k = 768;
            r.expert_ff = 641;
            CHECK(lie_qwen_experts_route_select(&r) == old_experts(r));
            ++cases;
          }
  for (unsigned tokens : {1u, 8u, 9u, 32u, 33u, 64u})
    for (unsigned used : {1u, 32u, 33u})
      for (unsigned type : {LIE_GGUF_Q4_K, LIE_GGUF_Q5_K,
                            LIE_GGUF_Q8_0, LIE_GGUF_IQ2_XXS,
                            LIE_GGUF_Q2_K, LIE_GGUF_F16})
        for (bool prefill : {false, true})
          for (unsigned mismatch = 0; mismatch < 5; ++mismatch) {
            lie_qwen_gated_experts_request r{{type, 2560, 640, 512},
                                              {type, 2560, 640, 512},
                                              tokens, used, prefill};
            if (mismatch == 1) r.up.storage_type = LIE_GGUF_F32;
            if (mismatch == 2) r.up.k = 2561;
            if (mismatch == 3) r.up.m = 641;
            if (mismatch == 4) r.up.experts = 511;
            CHECK(lie_qwen_gated_experts_route_select(&r) == old_gated(r));
            ++cases;
          }
  std::printf("Expert host routes match %u original cases; no GPU execution\n", cases);
  return 0;
}
