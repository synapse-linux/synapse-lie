// SPDX-License-Identifier: MIT
// Fixed-operand qualification for the gfx1151 F32 attention head pair.
#include "attention.hpp"
#include "attention_scalar_head_pair.hpp"

#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace lie::qwen_hip::attention;

namespace {
constexpr unsigned Heads = 24;
constexpr unsigned KvWidth = 2 * 256;
constexpr unsigned QWidth = Heads * 256;

void check(hipError_t status) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "%s\n", hipGetErrorString(status));
    std::exit(2);
  }
}

template<typename T>
class Buffer {
 public:
  explicit Buffer(std::size_t count) : size_(count) {
    check(hipMalloc(&data, count * sizeof(T)));
  }
  ~Buffer() { check(hipFree(data)); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void write(const T* host) const {
    check(hipMemcpy(data, host, size_ * sizeof(T), hipMemcpyHostToDevice));
  }
  void read(T* host) const {
    check(hipMemcpy(host, data, size_ * sizeof(T), hipMemcpyDeviceToHost));
  }
  T* data = nullptr;

 private:
  std::size_t size_;
};

std::uint32_t mix(std::uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  return x ^ (x >> 16);
}

float sample(std::size_t index, unsigned salt, float coeff) {
  const auto bits = mix(static_cast<std::uint32_t>(index) + salt);
  return static_cast<float>(static_cast<int>(bits & 65535u) - 32768) * coeff;
}

struct Case {
  const char* name;
  unsigned first, rows;
  bool sparse, empty;
};

bool run(Case c, bool timed) {
  const unsigned length = c.first + c.rows;
  const unsigned words = (length / 4 + 31) / 32;
  std::vector<float> q(std::size_t{c.rows} * QWidth);
  std::vector<__half> k(std::size_t{length} * KvWidth), v(k.size());
  for (std::size_t i = 0; i < q.size(); ++i) q[i] = sample(i, 32751, 0x1p-14f);
  for (std::size_t i = 0; i < k.size(); ++i) {
    k[i] = __float2half(sample(i, 267391, 0x1p-14f));
    v[i] = __float2half(sample(i, 519533, 0x1p-12f));
  }
  // Bits beyond a row's causal bound are also set on purpose.
  std::vector<std::uint32_t> mask(std::size_t{c.rows} * words);
  if (c.sparse && !c.empty) {
    for (unsigned row = 0; row < c.rows; ++row) {
      for (unsigned block = 0; block < words * 32; ++block) {
        if ((mix(row * 32719 + block) & 7) < 3) {
          mask[std::size_t{row} * words + block / 32] |= 1u << (block % 32);
        }
      }
      mask[std::size_t{row} * words] |= 1u;
    }
  }

  Buffer<float> dq(q.size()), control(q.size()), pair(q.size());
  Buffer<__half> dk(k.size()), dv(v.size());
  Buffer<std::uint32_t> dm(mask.size()), start(1);
  dq.write(q.data());
  dk.write(k.data());
  dv.write(v.data());
  dm.write(mask.data());
  start.write(&c.first);
  const auto* mask_ptr = c.sparse ? dm.data : nullptr;

  auto launch = [&](bool grouped) {
    if (grouped) {
      hipLaunchKernelGGL(AttentionScalarHeadPair, dim3(Heads / 2, c.rows), dim3(256),
                         0, nullptr, dq.data, dk.data, dv.data, mask_ptr, words, pair.data,
                         start.data);
    } else {
      hipLaunchKernelGGL(AttentionKernel, dim3(Heads, c.rows), dim3(256), 0, nullptr,
                         dq.data, dk.data, dv.data, mask_ptr, words, control.data, nullptr,
                         start.data, Heads, 2, 256, 4);
    }
    check(hipGetLastError());
  };
  launch(false);
  launch(true);
  check(hipDeviceSynchronize());
  std::vector<float> expected(q.size()), candidate(q.size());
  control.read(expected.data());
  pair.read(candidate.data());
  std::size_t finite = 0, empty = 0, different = 0, head_mismatches[2]{};
  float max_absolute = 0.0f;
  for (std::size_t i = 0; i < q.size(); ++i) {
    const auto row = i / QWidth;
    const bool expect_empty = c.empty && (c.first + row + 1) % 4 == 0;
    const bool equal = expect_empty
        ? std::isnan(expected[i]) && std::isnan(candidate[i])
        : std::isfinite(expected[i]) && std::isfinite(candidate[i]) &&
          std::bit_cast<std::uint32_t>(expected[i]) == std::bit_cast<std::uint32_t>(candidate[i]);
    if (expect_empty) ++empty;
    else ++finite;
    if (!equal) {
      if (!different) {
        std::fprintf(stderr, "%s first mismatch row=%zu col=%zu %a/%a\n",
                     c.name, row, i % QWidth, expected[i], candidate[i]);
      }
      ++different;
      ++head_mismatches[(i / 256) % 2];
      if (std::isfinite(expected[i]) && std::isfinite(candidate[i])) {
        max_absolute = std::fmax(max_absolute, std::abs(expected[i] - candidate[i]));
      }
    }
  }
  std::printf("check %s %zu %zu %zu\n", c.name, finite, empty, different);
  if (different) {
    std::fprintf(stderr, "%s mismatches even=%zu odd=%zu max_abs=%g\n",
                 c.name, head_mismatches[0], head_mismatches[1], max_absolute);
    if (timed) std::exit(3);
    return false;
  }
  if (!timed) return true;

  hipEvent_t begin = nullptr, end = nullptr;
  check(hipEventCreate(&begin));
  check(hipEventCreate(&end));
  for (unsigned round = 0; round < 6; ++round) {
    for (unsigned sample = 0; sample < 2; ++sample) {
      const bool grouped = ((sample ^ round) & 1) != 0;
      check(hipEventRecord(begin));
      launch(grouped);
      check(hipEventRecord(end));
      check(hipEventSynchronize(end));
      float elapsed = 0.0f;
      check(hipEventElapsedTime(&elapsed, begin, end));
      std::printf("sample %s %u %u %.9g\n", c.name, round, grouped, elapsed);
    }
  }
  check(hipEventDestroy(begin));
  check(hipEventDestroy(end));
  return true;
}
}

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "--build-info") == 0) {
    std::puts("lie-attention-scalar-head-pair gfx1151 exact-f32 fixture");
    return 0;
  }
  const bool timed = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
  if (argc != 2 || (!timed && std::strcmp(argv[1], "--check") != 0)) return 1;
  hipDeviceProp_t prop{};
  check(hipGetDeviceProperties(&prop, 0));
  if (std::strncmp(prop.gcnArchName, "gfx1151", 7) != 0 ||
      (prop.gcnArchName[7] != '\0' && prop.gcnArchName[7] != ':')) return 4;
  bool exact = true;
  exact &= run({"dense-tail", 249, 11, false, false}, false);
  exact &= run({"sparse-window", 8191, 13, true, false}, false);
  exact &= run({"sparse-empty", 4079, 9, true, true}, false);
  if (timed && !exact) return 3;
  exact &= run({"dense-pp2048", 0, 2048, false, false}, timed);
  exact &= run({"sparse-append2048", 6144, 2048, true, false}, timed);
  return exact ? 0 : 3;
}
