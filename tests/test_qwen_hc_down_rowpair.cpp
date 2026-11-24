// SPDX-License-Identifier: MIT
// Actual C17 binding/HIP entry, with a CPU recorder instead of a GPU enqueue.
#include "lie/qwen_hc_down_rowpair.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>

struct __half {};
using hipStream_t = void *;
struct dim3 {
  unsigned x, y, z;
  explicit dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1): x(a), y(b), z(c) {}
};
namespace lie::qwen_hip::hc_down_rowpair { constexpr int HcDownRowPairF16Kernel = 706; }
static unsigned launches, queries;
static int next_error;
static const void *seen_weights, *seen_input, *seen_output;
static void *seen_stream;
static void record(int symbol, dim3 grid, dim3 block, unsigned shared, void *stream,
    const __half *weights, const float *input, float *output) {
  assert(symbol == 706 && grid.x == 160 && grid.y == 1 && grid.z == 1);
  assert(block.x == 512 && block.y == 1 && block.z == 1 && shared == 0);
  ++launches; seen_stream = stream;
  seen_weights = weights; seen_input = input; seen_output = output;
}
static int error() { ++queries; return next_error; }
constexpr int hipSuccess = 0;
#define hipGetLastError error
#define hipLaunchKernelGGL(kernel, grid, block, shared, stream, ...) record(kernel, grid, block, shared, stream, __VA_ARGS__)
#include "../kernels/hip/qwen_flash/hc_down_rowpair_entry.inc"
#undef hipLaunchKernelGGL
#undef hipGetLastError

int main() {
  auto ptr = [](std::uintptr_t x) { return reinterpret_cast<void *>(x); };
  const lie_qwen_dense_request request{LIE_GGUF_F16, 10240, 320, 1, false, 0};
  const lie_qwen_hc_down_rowpair_binding binding{ptr(0x10000002),
    static_cast<float *>(ptr(0x20000004)), static_cast<float *>(ptr(0x30000004)),
    320u * 10240u * 2u, 10240u * 4u, 320u * 4u};
  lie_qwen_hc_down_rowpair_plan plan{};
  assert(lie_qwen_hc_down_rowpair_bind(&binding, &request, true, &plan));
  unsigned refusals = 0;
  auto refuse = [&](const lie_qwen_hc_down_rowpair_binding *b,
                    const lie_qwen_dense_request *r, bool ordinary = true) {
    lie_qwen_hc_down_rowpair_plan before;
    std::memset(&before, 0x6b, sizeof before); auto after = before;
    const auto calls = launches, q = queries;
    assert(!lie_qwen_hc_down_rowpair_bind(b, r, ordinary, &after));
    assert(std::memcmp(&before, &after, sizeof before) == 0);
    assert(lie_hip_qwen_hc_down_rowpair(b, r, ordinary, nullptr) == -1);
    assert(calls == launches && q == queries); ++refusals;
  };
  refuse(nullptr, &request); refuse(&binding, nullptr); refuse(&binding, &request, false);
  for (unsigned n: {0u, 2u, 8u, 32u, 2048u, UINT32_MAX}) {
    auto wrong = request; wrong.rows = n; refuse(&binding, &wrong);
  }
  for (unsigned n: {0u, 319u, 321u, 2560u, UINT32_MAX}) {
    auto wrong = request; wrong.m = n; refuse(&binding, &wrong);
  }
  for (unsigned n: {0u, 320u, 10239u, 10241u, UINT32_MAX}) {
    auto wrong = request; wrong.k = n; refuse(&binding, &wrong);
  }
  for (unsigned n: {0u, 8u, 30u, UINT32_MAX}) {
    auto wrong = request; wrong.storage_type = n; refuse(&binding, &wrong);
  }
  { auto wrong = request; wrong.prefill = true; refuse(&binding, &wrong); }
  for (unsigned field = 0; field < 18; ++field) {
    auto wrong = binding;
    switch (field) {
      case 0: wrong.weights = nullptr; break;
      case 1: wrong.input = nullptr; break;
      case 2: wrong.output = nullptr; break;
      case 3: --wrong.weight_bytes; break;
      case 4: --wrong.input_bytes; break;
      case 5: --wrong.output_bytes; break;
      case 6: wrong.weights = ptr(0x10000001); break;
      case 7: wrong.input = static_cast<float *>(ptr(0x20000002)); break;
      case 8: wrong.output = static_cast<float *>(ptr(0x30000002)); break;
      case 9: wrong.input = static_cast<const float *>(wrong.weights); break;
      case 10: wrong.output = static_cast<float *>(const_cast<void *>(wrong.weights)); break;
      case 11: wrong.output = const_cast<float *>(wrong.input); break;
      case 12: wrong.weights = ptr(UINTPTR_MAX - 1); break;
      case 13: wrong.input = static_cast<float *>(ptr(UINTPTR_MAX - 3)); break;
      case 14: wrong.output = static_cast<float *>(ptr(UINTPTR_MAX - 3)); break;
      case 15: wrong.weight_bytes = SIZE_MAX; break;
      case 16: wrong.input_bytes = SIZE_MAX; break;
      default: wrong.output_bytes = SIZE_MAX; break;
    }
    refuse(&wrong, &request);
  }
  assert(!lie_qwen_hc_down_rowpair_bind(&binding, &request, true, nullptr));
  assert(lie_hip_qwen_hc_down_rowpair(&binding, &request, true, ptr(0x40000000)) == 0);
  assert(seen_weights == binding.weights && seen_input == binding.input &&
         seen_output == binding.output && seen_stream == ptr(0x40000000));
  next_error = 1;
  assert(lie_hip_qwen_hc_down_rowpair(&binding, &request, true, nullptr) == -3);
  assert(launches == 2 && queries == 2);
  // Every candidate lane keeps the native five K groups and four elements.
  std::array<unsigned, 10240> counts{};
  unsigned ordered = 0;
  for (unsigned thread = 0; thread < 512; ++thread) {
    unsigned stage = 0;
    for (unsigned i = thread * 4; i < 10240; i += 2048, ++stage)
      for (unsigned j: {3u, 1u, 2u, 0u}) {
        assert(i + j == stage * 2048 + thread * 4 + j);
        ++counts[i + j]; ++ordered;
      }
    assert(stage == 5);
  }
  for (auto count: counts) assert(count == 1);
  for (unsigned block = 0; block < 160; ++block)
    assert(2 * block + 1 < 320);
  std::printf("{\"GPU_used\":false,\"refusals\":%u,\"actual_entry_launches\":%u,\"ordered_K_elements_per_row\":%u,\"all_320_rows_covered\":true,\"enqueue_error_preserved\":true}\n", refusals, launches, ordered);
}
