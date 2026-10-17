// SPDX-License-Identifier: MIT
#include "lie/qwen_hc.h"
#include "lie/gguf.h"
#include <cstdint>
#include <cstdio>
#include <initializer_list>

#define CHECK(x) do { if (!(x)) { \
  std::fprintf(stderr, "HC epilogue route mismatch at %d: %s\n", __LINE__, #x); \
  return false; \
} } while (0)

static std::uint32_t original_parts(std::uint32_t hidden, bool vec4) {
  std::uint64_t n = hidden;
  if (vec4) n = (n + 3) / 4;
  return static_cast<std::uint32_t>((n + 255) / 256);
}

static lie_qwen_hc_epilogue_route original(
    const lie_qwen_hc_epilogue_request& r) {
  lie_qwen_hc_epilogue_route p{};
  p.fused_inject = r.inject_output && r.has_inject &&
                   r.inject_storage_type == LIE_GGUF_F32;
  p.vectorized = !r.batch &&
                 (r.xn_half ||
                  (r.matrix_rows && r.streams == 4 && r.hidden % 4 == 0));
  p.consume_deferred = !r.batch && r.has_deferred && r.normed &&
                       !r.xn_half && r.fused_raw_projection && !r.produce_q8;
  p.needs_inject_projection = r.inject_output && r.has_inject && !p.fused_inject;
  p.refresh_f32_for_inject = !r.batch && p.needs_inject_projection && r.xn_half;
  p.inject_parts = p.fused_inject ? original_parts(r.hidden, p.vectorized) : 1;
  if (r.batch) p.kind = LIE_QWEN_HC_EPILOGUE_SCALAR;
  else if (r.fused_scalar_projection) p.kind = LIE_QWEN_HC_EPILOGUE_SCALAR_UP;
  else if (r.xn_half) p.kind = r.fused_projection ?
      LIE_QWEN_HC_EPILOGUE_HALF_FUSED : LIE_QWEN_HC_EPILOGUE_HALF;
  else if (p.consume_deferred) p.kind = LIE_QWEN_HC_EPILOGUE_DEFERRED;
  else if (r.fused_raw_projection && r.produce_q8)
    p.kind = LIE_QWEN_HC_EPILOGUE_RAW_Q8;
  else if (r.fused_raw_projection) p.kind = LIE_QWEN_HC_EPILOGUE_RAW_F16;
  else p.kind = p.vectorized ? LIE_QWEN_HC_EPILOGUE_VEC4 :
                               LIE_QWEN_HC_EPILOGUE_SCALAR;
  return p;
}

static bool compare(const lie_qwen_hc_epilogue_request& r) {
  lie_qwen_hc_epilogue_route got{};
  CHECK(lie_qwen_hc_epilogue_route_make(&r, &got));
  const auto want = original(r);
  CHECK(got.kind == want.kind);
  CHECK(got.consume_deferred == want.consume_deferred);
  CHECK(got.fused_inject == want.fused_inject);
  CHECK(got.vectorized == want.vectorized);
  CHECK(got.needs_inject_projection == want.needs_inject_projection);
  CHECK(got.refresh_f32_for_inject == want.refresh_f32_for_inject);
  CHECK(got.inject_parts == want.inject_parts);
  return true;
}

int main() {
  lie_qwen_hc_epilogue_route unchanged{};
  unchanged.inject_parts = 991;
  if (lie_qwen_hc_epilogue_route_make(nullptr, &unchanged) ||
      lie_qwen_hc_epilogue_route_make(nullptr, nullptr) ||
      unchanged.inject_parts != 991) return 1;
  unsigned cases = 0;
  for (std::uint32_t hidden : {2560u, 2561u, 3072u})
    for (std::uint32_t streams : {3u, 4u})
      for (std::uint32_t inject_type : {LIE_GGUF_F32, LIE_GGUF_F16,
                                        LIE_GGUF_Q8_0})
        for (unsigned bits = 0; bits < 2048; ++bits) {
          const auto bit = [bits](unsigned i) { return (bits & (1u << i)) != 0; };
          const lie_qwen_hc_epilogue_request r{
              hidden, streams, inject_type,
              bit(0), bit(1), bit(2), bit(3), bit(4), bit(5), bit(6),
              bit(7), bit(8), bit(9), bit(10)};
          if (!compare(r)) return 1;
          ++cases;
        }
  std::printf("HC epilogue route matched %u original host cases; no GPU execution\n",
              cases);
  return 0;
}
