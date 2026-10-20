// SPDX-License-Identifier: MIT
#include "lie/qwen_hc.h"
#include "lie/gguf.h"
#include <cstdint>
#include <cstdio>
#include <initializer_list>

#define CHECK(x) do { if (!(x)) { \
  std::fprintf(stderr, "HC projection route mismatch at %d: %s\n", __LINE__, #x); \
  return false; \
} } while (0)

static lie_qwen_hc_projection_route selected_reference(
    const lie_qwen_hc_projection_request& r) {
  lie_qwen_hc_projection_route p{};
  p.extras = r.rows <= r.max_batch && r.hidden <= r.max_half_cols;
  p.fused_projection =
      r.xn_half && r.rows >= 96 && p.extras && r.streams == 4 &&
      r.hidden == 2560 && r.rank == 320 &&
      r.up.storage_type == LIE_GGUF_Q8_0 && r.up.rows == r.hc_dim &&
      r.up.cols == r.rank;
  p.fused_raw_projection =
      !r.xn_half && r.rows >= 96 && p.extras && r.streams == 4 &&
      r.hidden == 2560 && r.rank == 320 &&
      r.down.storage_type == LIE_GGUF_F16 && r.down.rows == r.rank &&
      r.down.cols == r.hc_dim && r.up.storage_type == LIE_GGUF_F16 &&
      r.up.rows == r.hc_dim && r.up.cols == r.rank &&
      (!r.inject_output || !r.has_inject ||
       r.inject.storage_type == LIE_GGUF_F32);
  p.fused_scalar_projection =
      !r.xn_half && (r.rows == 1 ||
                    (r.rows >= 2 && r.rows <= 8 && r.exact_verify_pair)) &&
      !r.matrix_rows && r.streams == 4 &&
      r.hidden == 2560 && r.rank == 320 &&
      r.down.storage_type == LIE_GGUF_F16 && r.down.rows == r.rank &&
      r.down.cols == r.hc_dim && r.up.storage_type == LIE_GGUF_F16 &&
      r.up.rows == r.hc_dim && r.up.cols == r.rank &&
      (!r.inject_output || !r.has_inject ||
       r.inject.storage_type == LIE_GGUF_F32);
  return p;
}

static bool compare(const lie_qwen_hc_projection_request& r) {
  lie_qwen_hc_projection_route got{};
  CHECK(lie_qwen_hc_projection_route_make(&r, &got));
  const auto want = selected_reference(r);
  CHECK(got.extras == want.extras);
  CHECK(got.fused_projection == want.fused_projection);
  CHECK(got.fused_raw_projection == want.fused_raw_projection);
  CHECK(got.fused_scalar_projection == want.fused_scalar_projection);
  return true;
}

int main() {
  if (lie_qwen_hc_projection_route_make(nullptr, nullptr)) return 1;
  unsigned cases = 0;
  for (std::uint32_t rows : {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u,
                             95u, 96u, 2048u, 2049u})
    for (bool xn_half : {false, true})
      for (bool matrix_rows : {false, true})
        for (std::uint32_t up_type : {LIE_GGUF_F16, LIE_GGUF_Q8_0,
                                      LIE_GGUF_Q4_K})
          for (std::uint32_t down_type : {LIE_GGUF_F16, LIE_GGUF_Q8_0})
            for (bool has_inject : {false, true})
              for (bool inject_output : {false, true})
                for (std::uint32_t inject_type : {LIE_GGUF_F32,
                                                  LIE_GGUF_Q8_0}) {
                  const lie_qwen_hc_projection_request base{
                      rows, 2048, 2560, 2560, 4, 320, 10240,
                      {down_type, 320, 10240}, {up_type, 10240, 320},
                      {inject_type, 10240, 320}, xn_half, matrix_rows,
                      inject_output, has_inject, false};
                  if (!compare(base)) return 1;
                  auto pair = base;
                  pair.exact_verify_pair = true;
                  if (!compare(pair)) return 1;
                  ++cases;
                  auto altered = base;
                  altered.max_batch = 95;
                  if (!compare(altered)) return 1;
                  altered = base; altered.max_half_cols = 2559;
                  if (!compare(altered)) return 1;
                  altered = base; altered.hidden = 2561;
                  if (!compare(altered)) return 1;
                  altered = base; altered.streams = 3;
                  if (!compare(altered)) return 1;
                  altered = base; altered.rank = 319;
                  if (!compare(altered)) return 1;
                  altered = base; altered.hc_dim = 10239;
                  if (!compare(altered)) return 1;
                  altered = base; altered.up.rows = 10239;
                  if (!compare(altered)) return 1;
                  altered = base; altered.up.cols = 319;
                  if (!compare(altered)) return 1;
                  altered = base; altered.down.rows = 319;
                  if (!compare(altered)) return 1;
                  altered = base; altered.down.cols = 10239;
                  if (!compare(altered)) return 1;
                  cases += 10;
                }
  std::printf("HC projection route matched %u selected host cases; no GPU execution\n",
              cases);
  return 0;
}
