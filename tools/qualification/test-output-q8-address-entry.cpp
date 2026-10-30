// SPDX-License-Identifier: MIT
// Execute actual private enqueue against a CPU-only launch recorder.
#include "output-q8-address-probe.h"
#include <array>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <vector>

struct __half {};
using hipStream_t = void *;
struct dim3 {
  unsigned x, y, z;
  explicit dim3(unsigned a=1, unsigned b=1, unsigned c=1): x(a), y(b), z(c) {}
};
namespace lie::qwen_hip::f16_projection {
template<int Mode> inline constexpr int DenseF16OutputQ8AddressKernel = 10 + Mode;
struct AttentionProjectionOutput { std::array<uint64_t, 9> words; };
static_assert(sizeof(AttentionProjectionOutput) == 72);
}
struct Launch { int kernel; dim3 grid, block; void *stream; std::vector<uintptr_t> args; };
static std::vector<Launch> launches;
static unsigned queries, fail_query, frames;
template<class T> static uintptr_t argument(T value) {
  if constexpr (std::is_pointer_v<T>) return reinterpret_cast<uintptr_t>(value);
  else if constexpr (std::is_integral_v<T>) return static_cast<uintptr_t>(value);
  else {
    static_assert(std::is_same_v<T, lie::qwen_hip::f16_projection::AttentionProjectionOutput>);
    for (auto word: value.words) assert(word == 0);
    ++frames;
    return 0;
  }
}
template<class... T> static void record(int kernel, dim3 grid, dim3 block,
    unsigned shared, void *stream, T... args) {
  assert(shared == 0);
  launches.push_back({kernel, grid, block, stream, {argument(args)...}});
}
constexpr int hipSuccess = 0;
static int error() { return ++queries == fail_query ? 1 : 0; }
#define hipGetLastError error
#define hipLaunchKernelGGL(kernel,grid,block,lds,stream,...) record(kernel,grid,block,lds,stream,__VA_ARGS__)
#include "output-q8-address-entry.inc"
#undef hipGetLastError
#undef hipLaunchKernelGGL

int main() {
  const auto pointer = [](uintptr_t v) { return reinterpret_cast<void *>(v); };
  const std::array<uintptr_t, 3> bases{0x10000000, 0x20000000, 0x30000000};
  const auto entries = std::array{lie_qualify_output_q8_native64, lie_qualify_output_q8_buffer32};
  void *stream = pointer(0x40000000);
  unsigned accepted = 0, refused = 0, sticky = 0;
  for (unsigned mode = 0; mode < 2; ++mode)
    for (unsigned phase = 0; phase < 16; phase += 2)
      for (uint32_t n: {1024u, 1025u, 1055u, 1056u, 2047u, 2048u, 2049u, 8192u}) {
        auto raw = bases; raw[0] += phase;
        auto call = [&](const auto &b, uint32_t t, uint32_t m, uint32_t k) {
          return entries[mode](pointer(b[0]), pointer(b[1]), static_cast<float *>(pointer(b[2])), t, m, k, stream);
        };
        launches.clear(); queries = fail_query = frames = 0;
        assert(call(raw, n, 2560, 6144));
        assert(queries == 1 && frames == 1 && launches.size() == 1);
        const auto &a = launches[0];
        assert(a.kernel == int(10 + mode) && a.grid.x == (n + 127) / 128 && a.grid.y == 10 && a.grid.z == 1);
        assert(a.block.x == 256 && a.block.y == 1 && a.block.z == 1 && a.stream == stream);
        assert((a.args == std::vector<uintptr_t>{raw[0], raw[1], raw[2], n, 2560, 6144, 0, 0, 0, 0, 0, 0}));
        ++accepted;
        auto refuse = [&](const auto &b, uint32_t t, uint32_t m, uint32_t k) {
          const auto count = launches.size();
          const auto prior = queries;
          assert(!call(b, t, m, k) && launches.size() == count && queries == prior);
          ++refused;
        };
        for (unsigned i = 0; i < 3; ++i) {
          auto bad = raw; bad[i] = 0; refuse(bad, n, 2560, 6144);
          bad = raw; ++bad[i]; refuse(bad, n, 2560, 6144);
          bad = raw; bad[i] = (UINTPTR_MAX - 15) & ~uintptr_t(15); refuse(bad, n, 2560, 6144);
        }
        refuse(raw, 0, 2560, 6144); refuse(raw, 1023, 2560, 6144); refuse(raw, 8193, 2560, 6144);
        refuse(raw, n, 2559, 6144); refuse(raw, n, 2561, 6144);
        refuse(raw, n, 2560, 6143); refuse(raw, n, 2560, 6145);
        lie_qwen_f16_projection_plan untouched;
        std::memset(&untouched, 0xa5, sizeof(untouched));
        const auto old = untouched;
        assert(!lie_output_q8_binding_plan(pointer(raw[0]), pointer(raw[1]), pointer(raw[2]), n, 2561, 6144, &untouched));
        assert(std::memcmp(&untouched, &old, sizeof(old)) == 0);
        assert(!lie_output_q8_binding_plan(pointer(raw[0]), pointer(raw[1]), pointer(raw[2]), n, 2560, 6144, nullptr));
        refused += 2;
        launches.clear(); queries = frames = 0; fail_query = 1;
        assert(!call(raw, n, 2560, 6144) && launches.size() == 1 && queries == 1);
        ++sticky;
      }
  std::printf("{\"GPU_used\":false,\"matched_entries\":2,\"accepted_shape_alignment_arms\":%u,"
              "\"pre_enqueue_refusals\":%u,\"sticky_failure_checks\":%u,"
              "\"explicit_kernel_arguments\":12,\"kernarg_bytes\":160}\n", accepted, refused, sticky);
}
