// SPDX-License-Identifier: MIT
#include "lie/qwen_matrix.h"
#include <cstdio>
#include <initializer_list>

#define CHECK(x) do { if (!(x)) { \
  std::fprintf(stderr, "GatedDense route mismatch at %d: %s\n", __LINE__, #x); \
  return 1; \
} } while (0)

static bool old_f16(const lie_qwen_gated_dense_request& r) {
  const lie_qwen_dense_request down{r.down.storage_type, r.down.k, r.down.m,
                                    r.rows, r.prefill, r.max_half_cols};
  lie_qwen_dense_route route{};
  return lie_qwen_dense_route_make(&down, &route, nullptr) == LIE_OK &&
         route == LIE_QWEN_DENSE_Q8_F16;
}

static lie_qwen_gated_dense_route old_pre(const lie_qwen_gated_dense_request& r) {
  const bool matrix = lie_qwen_matrix_rows(r.prefill, r.rows);
  if (!matrix && r.up.storage_type == LIE_GGUF_Q8_0 &&
      r.gate.storage_type == LIE_GGUF_Q8_0 && r.up.m == r.gate.m &&
      r.up.k == r.gate.k) return LIE_QWEN_GATED_VEC_PAIR;
  if (r.rows >= 96 && r.rows <= r.max_batch && r.has_down &&
      r.up.storage_type == LIE_GGUF_Q8_0 &&
      r.gate.storage_type == LIE_GGUF_Q8_0 && r.up.m == 640 &&
      r.gate.m == r.up.m && r.up.k == 2560 && r.gate.k == r.up.k &&
      r.down.k == r.up.m && old_f16(r)) return LIE_QWEN_GATED_SHARED_HALF;
  return LIE_QWEN_GATED_GENERIC;
}

static lie_qwen_gated_dense_route old_activation(
    const lie_qwen_gated_dense_request& r) {
  if (r.has_down && r.down.k == r.up.m &&
      lie_qwen_matrix_rows(r.prefill, r.rows) && r.rows <= r.max_batch) {
    if (old_f16(r)) return LIE_QWEN_GATED_HALF_ACT;
    if (r.down.storage_type == LIE_GGUF_Q8_0)
      return LIE_QWEN_GATED_Q8_ACT;
  }
  return LIE_QWEN_GATED_GENERIC;
}

int main() {
  CHECK(lie_qwen_gated_dense_pre_route(nullptr) == LIE_QWEN_GATED_GENERIC);
  CHECK(lie_qwen_gated_dense_activation_route(nullptr) == LIE_QWEN_GATED_GENERIC);
  unsigned cases = 0;
  for (unsigned rows : {0u, 1u, 8u, 9u, 95u, 96u, 1024u, 2049u})
    for (unsigned max_batch : {8u, 96u, 1024u})
      for (bool prefill : {false, true})
        for (bool has_down : {false, true})
          for (unsigned up_type : {LIE_GGUF_Q8_0, LIE_GGUF_F16})
            for (unsigned gate_type : {LIE_GGUF_Q8_0, LIE_GGUF_F16})
              for (unsigned up_m : {640u, 641u})
                for (unsigned down_m : {2048u, 2047u})
                  for (unsigned down_k : {640u, 641u})
                    for (unsigned max_half : {2559u, 2560u}) {
                      lie_qwen_gated_dense_request r{
                          {up_type, 2560, up_m}, {gate_type, 2560, up_m},
                          {LIE_GGUF_Q8_0, down_k, down_m}, rows, max_batch,
                          max_half, prefill, has_down};
                      CHECK(lie_qwen_gated_dense_pre_route(&r) == old_pre(r));
                      CHECK(lie_qwen_gated_dense_activation_route(&r) ==
                            old_activation(r));
                      ++cases;
                      r.gate.k = 2561;
                      CHECK(lie_qwen_gated_dense_pre_route(&r) == old_pre(r));
                      r.up.k = 2561;
                      CHECK(lie_qwen_gated_dense_pre_route(&r) == old_pre(r));
                      r.up.k = r.gate.k = 2560;
                      r.down.storage_type = LIE_GGUF_F16;
                      CHECK(lie_qwen_gated_dense_pre_route(&r) == old_pre(r));
                      CHECK(lie_qwen_gated_dense_activation_route(&r) ==
                            old_activation(r));
                    }
  std::printf("GatedDense host routes match %u original cases; no GPU execution\n", cases);
  return 0;
}
