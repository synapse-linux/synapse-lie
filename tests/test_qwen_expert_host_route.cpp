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

struct old_moe_choice {
  bool iq2, compact, wmma, pair, wide_down, generic_q2;
  lie_qwen_moe_epilogue_route epilogue;
};
// Frozen executor predicates, evaluated independently of the C17 planner.
static old_moe_choice old_moe(const lie_qwen_moe_host_request& r,
                              unsigned tile_rows, unsigned tiles64,
                              unsigned down_tiles) {
  const bool expert_rows = r.prefill || r.tokens > 32;
  const bool matrix_rows = r.prefill || r.tokens > 8;
  const bool iq2 = expert_rows && r.gate.storage_type == LIE_GGUF_IQ2_XXS &&
      r.up.storage_type == LIE_GGUF_IQ2_XXS &&
      r.down.storage_type == LIE_GGUF_Q2_K && r.hidden_size == 2560 &&
      r.expert_ff == 640 && r.down.k == 768;
  const bool compact = iq2 && !r.wide_mixer &&
      (r.tokens == 2048 || r.tokens == 4096 || r.tokens == 8192) &&
      r.hc_count == 4 && r.hc_low_rank == 320 && r.used > 0 &&
      r.used <= 32 && r.output_is_block;
  const bool wmma = expert_rows &&
      (r.gate.storage_type == LIE_GGUF_Q4_K ||
       r.gate.storage_type == LIE_GGUF_Q5_K) &&
      r.up.storage_type == r.gate.storage_type &&
      (r.down.storage_type == LIE_GGUF_Q5_1 ||
       r.down.storage_type == LIE_GGUF_Q8_0) &&
      r.hidden_size % 256 == 0 && r.expert_ff % 64 == 0;
  const bool pair = r.tokens >= 1024 && tile_rows == 48;
  const bool wide_down = (r.down.storage_type == LIE_GGUF_Q5_1 ||
                          r.down.storage_type == LIE_GGUF_Q8_0) &&
      tile_rows == 48 && tiles64 != 0 && tiles64 * 4 <= down_tiles * 3;
  const bool generic_q2 = expert_rows &&
      r.down.storage_type == LIE_GGUF_Q2_K && r.expert_ff == 640 &&
      r.down.k == 768;
  auto epilogue = LIE_QWEN_MOE_EPILOGUE_SCALAR;
  if (wmma || compact) epilogue = LIE_QWEN_MOE_EPILOGUE_F16;
  else if (iq2 && !r.wide_mixer && r.tokens >= 16 && r.hc_count == 4 &&
           r.used > 0 && r.used <= 32 && r.output_is_block)
    epilogue = LIE_QWEN_MOE_EPILOGUE_F32_PENDING;
  else if (matrix_rows) epilogue = LIE_QWEN_MOE_EPILOGUE_VEC4;
  return {iq2, compact, wmma, pair, wide_down, generic_q2, epilogue};
}

int main() {
  CHECK(lie_qwen_experts_route_select(nullptr) == LIE_QWEN_EXPERTS_VECTOR);
  CHECK(lie_qwen_gated_experts_route_select(nullptr) ==
        LIE_QWEN_GATED_EXPERTS_GENERIC);
  CHECK(!lie_qwen_moe_host_admit(nullptr).iq2_wmma);
  CHECK(lie_qwen_moe_host_dispatch_select(nullptr, {}, 48, 1, 1).epilogue ==
        LIE_QWEN_MOE_EPILOGUE_SCALAR);
  const lie_qwen_gated_experts_request q4_gate_up{
      {LIE_GGUF_Q4_K, 2560, 640, 512},
      {LIE_GGUF_Q4_K, 2560, 640, 512}, 64, 10, true};
  CHECK(lie_qwen_gated_experts_route_select(&q4_gate_up) ==
        LIE_QWEN_GATED_EXPERTS_Q4_PAIR);
  const lie_qwen_experts_request mxfp4_down{
      {LIE_GGUF_MXFP4, 640, 2560, 512}, 640, 1, 64, 640, true};
  CHECK(lie_qwen_experts_route_select(&mxfp4_down) ==
        LIE_QWEN_EXPERTS_VECTOR);
  auto full_prefill = mxfp4_down;
  full_prefill.tokens = 2048;
  full_prefill.rows = 20480;
  CHECK(lie_qwen_experts_mxfp4_mmq_candidate(&full_prefill));
  CHECK(!lie_qwen_experts_mxfp4_mmq_candidate(&mxfp4_down));
  CHECK(!lie_qwen_experts_mxfp4_mmq_candidate(nullptr));
  full_prefill.rows--;
  CHECK(!lie_qwen_experts_mxfp4_mmq_candidate(&full_prefill));
  full_prefill.rows++;
  full_prefill.prefill = false;
  CHECK(!lie_qwen_experts_mxfp4_mmq_candidate(&full_prefill));
  const lie_qwen_moe_host_request mixed_q4{
      {LIE_GGUF_Q4_K, 2560, 640, 512},
      {LIE_GGUF_Q4_K, 2560, 640, 512},
      {LIE_GGUF_MXFP4, 640, 2560, 512},
      64, 10, 2560, 640, 4, 320, true, false, true};
  const auto mixed_admission = lie_qwen_moe_host_admit(&mixed_q4);
  const auto mixed_dispatch =
      lie_qwen_moe_host_dispatch_select(&mixed_q4, mixed_admission, 64, 0, 10);
  CHECK(!mixed_admission.iq2_wmma && !mixed_admission.compact_down);
  CHECK(!mixed_dispatch.wmma_experts && !mixed_dispatch.generic_q2_down);
  CHECK(mixed_dispatch.epilogue == LIE_QWEN_MOE_EPILOGUE_VEC4);
  auto ud_q4 = mixed_q4;
  ud_q4.tokens = 2048;
  for (auto down_type : {LIE_GGUF_Q5_1, LIE_GGUF_Q8_0}) {
    ud_q4.down.storage_type = down_type;
    const auto ud_dispatch = lie_qwen_moe_host_dispatch_select(&ud_q4, {}, 48, 12, 20);
    CHECK(lie_qwen_moe_q4_wide_down_eligible(&ud_q4, ud_dispatch, 128, 10));
    CHECK(!lie_qwen_moe_q4_wide_down_eligible(&ud_q4, ud_dispatch, 64, 10));
    CHECK(!lie_qwen_moe_q4_wide_down_eligible(&ud_q4, ud_dispatch, 128, 0));
    ud_q4.prefill = false;
    CHECK(!lie_qwen_moe_q4_wide_down_eligible(&ud_q4, ud_dispatch, 128, 10));
    ud_q4.prefill = true;
  }
  ud_q4.down.storage_type = LIE_GGUF_MXFP4;
  CHECK(lie_qwen_moe_mxfp4_mixed_prefill_eligible(&ud_q4));
  CHECK(!lie_qwen_moe_mxfp4_mixed_prefill_eligible(&mixed_q4));
  CHECK(!lie_qwen_moe_mxfp4_mixed_prefill_eligible(nullptr));
  const auto early = lie_qwen_moe_q4_mixed_gate_limit("0");
  const auto ordinary = lie_qwen_moe_q4_mixed_gate_limit(nullptr);
  const auto diagnostic = lie_qwen_moe_q4_mixed_gate_limit("1");
  CHECK(early == 8192 && ordinary == 262144 && diagnostic == ordinary);
  CHECK(lie_qwen_moe_q4_mixed_gate_limit("") == early);
  CHECK(lie_qwen_moe_q4_mixed_gate_limit("other") == early);
  for (uint32_t prefix = 0; prefix <= 264192; prefix += 2048) {
    constexpr uint32_t chunk = 2048;
    constexpr uint32_t capacity = 264192;
    for (const auto limit : {early, ordinary, diagnostic}) {
      CHECK(lie_qwen_moe_q4_mixed_gate_prefix(prefix, chunk, capacity, true, limit) ==
            (prefix < limit));
      CHECK(lie_qwen_moe_q4_mixed_gate_prefix(prefix, chunk, capacity, false, limit) ==
            (prefix == 0));
      CHECK(!lie_qwen_moe_q4_mixed_gate_prefix(prefix + 1, chunk, capacity, true, limit));
      CHECK(!lie_qwen_moe_q4_mixed_gate_prefix(prefix, chunk - 1, capacity, true, limit));
      CHECK(!lie_qwen_moe_q4_mixed_gate_prefix(prefix, chunk, prefix + chunk - 1, true, limit));
    }
  }
  CHECK(!lie_qwen_moe_q4_mixed_gate_prefix(UINT32_MAX, 2048, 262144, true, ordinary));
    const auto legacy = lie_qwen_q4_prefill_plan_resolve(false, nullptr);
    CHECK(!legacy.defer_residual && !legacy.wide_down && !legacy.mixed_tiles &&
          !legacy.wide_pair && !legacy.fused_gdn);
    const lie_qwen_q4_prefill_overrides empty{};
    const auto automatic = lie_qwen_q4_prefill_plan_resolve(true, &empty);
    CHECK(automatic.defer_residual && automatic.wide_down && automatic.mixed_tiles &&
          automatic.wide_pair && automatic.fused_gdn);
    const lie_qwen_q4_prefill_overrides explicit_routes{"1", "1", "0", "1", "01"};
    const auto explicit_plan = lie_qwen_q4_prefill_plan_resolve(true, &explicit_routes);
    CHECK(explicit_plan.defer_residual && explicit_plan.wide_down && !explicit_plan.mixed_tiles &&
          explicit_plan.wide_pair && !explicit_plan.fused_gdn);
    const lie_qwen_q4_prefill_overrides gdn_only{nullptr, nullptr, nullptr, nullptr, "1"};
    const auto existing_gdn = lie_qwen_q4_prefill_plan_resolve(true, &gdn_only);
    CHECK(!existing_gdn.defer_residual && !existing_gdn.wide_down && !existing_gdn.mixed_tiles &&
          !existing_gdn.wide_pair && existing_gdn.fused_gdn);
    CHECK(lie_qwen_q4_prefill_qualified_chunk(0, 2048, 4096));
    CHECK(!lie_qwen_q4_prefill_qualified_chunk(2048, 2048, 4096));
    for (uint32_t prefix = 0; prefix < 8192; prefix += 2048) {
      CHECK(lie_qwen_q4_prefill_qualified_chunk(prefix, 2048, 262273));
      CHECK(!lie_qwen_q4_prefill_qualified_chunk(prefix + 1, 2048, 262273));
      CHECK(!lie_qwen_q4_prefill_qualified_chunk(prefix, 2047, 262273));
    }
    CHECK(!lie_qwen_q4_prefill_qualified_chunk(8192, 2048, 262273));
    for (uint32_t prefix = 0; prefix <= 262144; prefix += 2048) {
      CHECK(lie_qwen_q4_prefill_chunk_selected(prefix, 2048, 262273, false) == (prefix < 8192));
      CHECK(lie_qwen_q4_prefill_chunk_selected(prefix, 2048, 262273, true) == (prefix < 20480));
      CHECK(!lie_qwen_q4_prefill_chunk_selected(prefix + 1, 2048, 262273, true));
      CHECK(!lie_qwen_q4_prefill_chunk_selected(prefix, 2047, 262273, true));
      for (uint32_t n = 1; n <= 8; ++n)
        CHECK(!lie_qwen_q4_prefill_chunk_selected(prefix, n, 262273, true));
    }
    CHECK(lie_qwen_q4_prefill_chunk_selected(0, 2048, 4096, true));
    CHECK(!lie_qwen_q4_prefill_chunk_selected(2048, 2048, 4096, true));
    CHECK(!lie_qwen_q4_prefill_chunk_selected(8192, 2048, 262272, true));
    CHECK(!lie_qwen_q4_prefill_chunk_selected(UINT32_MAX, 2048, 262273, true));
    CHECK(!lie_qwen_q4_prefill_qualified_chunk(0, 2048, 4097));
    CHECK(!lie_qwen_q4_prefill_qualified_chunk(UINT32_MAX, 2048, 262273));
  CHECK(!lie_qwen_moe_q4_wide_down_eligible(&ud_q4, {true,true,false,false,
        LIE_QWEN_MOE_EPILOGUE_F16}, 128, 10));
  for (const uint32_t rows : {64u, 128u}) {
    const auto mx_dispatch = lie_qwen_moe_host_dispatch_select(&ud_q4, {}, 48, 12, 20);
    CHECK(!mx_dispatch.wmma_experts);
    CHECK(mx_dispatch.epilogue == LIE_QWEN_MOE_EPILOGUE_VEC4);
    CHECK(lie_qwen_moe_mxfp4_wide_down_eligible(&ud_q4, mx_dispatch, rows, 10));
    CHECK(!lie_qwen_moe_mxfp4_wide_down_eligible(&ud_q4, mx_dispatch, 48, 10));
    auto retained = ud_q4;
    retained.output_is_block = false;
    const auto retained_dispatch = lie_qwen_moe_host_dispatch_select(&retained, {}, 48, 12, 20);
    CHECK(retained_dispatch.epilogue == mx_dispatch.epilogue);
    CHECK(lie_qwen_moe_mxfp4_wide_down_eligible(&retained, retained_dispatch, rows, 10));
    ud_q4.prefill = false;
    CHECK(!lie_qwen_moe_mxfp4_wide_down_eligible(&ud_q4, mx_dispatch, rows, 10));
    CHECK(!lie_qwen_moe_mxfp4_mixed_prefill_eligible(&ud_q4));
    ud_q4.prefill = true;
    ud_q4.gate.storage_type = LIE_GGUF_IQ2_XXS;
    CHECK(!lie_qwen_moe_mxfp4_wide_down_eligible(&ud_q4, mx_dispatch, rows, 10));
    CHECK(!lie_qwen_moe_mxfp4_mixed_prefill_eligible(&ud_q4));
    ud_q4.gate.storage_type = LIE_GGUF_Q4_K;
  }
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
  unsigned moe_cases = 0;
  for (unsigned tokens : {1u, 8u, 9u, 16u, 32u, 33u, 1023u, 1024u,
                          2048u, 4096u, 8192u})
    for (unsigned gate : {LIE_GGUF_IQ2_XXS, LIE_GGUF_Q4_K,
                          LIE_GGUF_Q5_K, LIE_GGUF_F16})
      for (unsigned down : {LIE_GGUF_Q2_K, LIE_GGUF_Q5_1,
                            LIE_GGUF_Q8_0})
        for (bool prefill : {false, true})
          for (bool wide_mixer : {false, true})
            for (unsigned tile_rows : {48u, 64u})
              for (unsigned tiles64 : {0u, 2u, 4u}) {
                lie_qwen_moe_host_request r{
                    {gate, 2560, 640, 512}, {gate, 2560, 640, 512},
                    {down, 768, 2560, 512}, tokens, 8, 2560, 640,
                    4, 320, prefill, wide_mixer, true};
                for (unsigned mutation = 0; mutation < 7; ++mutation) {
                  if (mutation == 1) r.up.storage_type = LIE_GGUF_F16;
                  if (mutation == 2) r.hidden_size = 2305;
                  if (mutation == 3) r.expert_ff = 641;
                  if (mutation == 4) r.hc_low_rank = 321;
                  if (mutation == 5) r.used = 33;
                  if (mutation == 6) r.output_is_block = false;
                  const auto expected = old_moe(r, tile_rows, tiles64, 4);
                  const auto a = lie_qwen_moe_host_admit(&r);
                  const auto d = lie_qwen_moe_host_dispatch_select(
                      &r, a, tile_rows, tiles64, 4);
                  CHECK(a.iq2_wmma == expected.iq2);
                  CHECK(a.compact_down == expected.compact);
                  CHECK(d.wmma_experts == expected.wmma);
                  CHECK(d.pair_map == expected.pair);
                  CHECK(d.wide_down == expected.wide_down);
                  CHECK(d.generic_q2_down == expected.generic_q2);
                  CHECK(d.epilogue == expected.epilogue);
                  ++moe_cases;
                  r = {{gate, 2560, 640, 512}, {gate, 2560, 640, 512},
                       {down, 768, 2560, 512}, tokens, 8, 2560, 640,
                       4, 320, prefill, wide_mixer, true};
                }
              }
  std::printf("Expert host routes match %u original cases; no GPU execution\n", cases);
  std::printf("MoeExperts host routes match %u original cases; no GPU execution\n",
              moe_cases);
  return 0;
}
