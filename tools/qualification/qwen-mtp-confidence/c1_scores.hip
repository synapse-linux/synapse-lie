// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#include "lie/hip_qwen_attention.h"
#include "lie/qwen_attention_model.h"
#include "attention.hpp"
#if defined(LIE_QWEN_F32_HEAD_PAIR_ENABLED) && LIE_QWEN_F32_HEAD_PAIR_ENABLED
#include "attention_scalar_head_pair.hpp"
#include "attention_scalar_head_triple.hpp"
#include "lie/kernel_plan.h"
#include "attention_merge_pack_q8.hpp"
#endif

#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace lie::qwen_hip::attention;

// Each candidate must use the same key load schedule as its control.
#if !LIE_QWEN_ATTENTION_ORDERED_DENSE_GFX1151 || !LIE_QWEN_F32_HEAD_PAIR_ENABLED
#error "Build this fixture with the gfx1151 provider attention flags"
#endif
#if defined(SCORE_TEST_AR) && SCORE_TEST_AR == 1
#define SCORE_CONTROL AttentionScalarHeadQuadDenseDpp
#define SCORE_CANDIDATE AttentionScalarHeadQuadScatterAr
#elif defined(SCORE_TEST_AR) && SCORE_TEST_AR == 0
#define SCORE_CONTROL AttentionScalarHeadQuadScorePrefetch
#define SCORE_CANDIDATE AttentionScalarHeadQuadScatter
#else
#error "Set SCORE_TEST_AR to 1 (AR) or 0 (MTP)"
#endif

static void check(hipError_t result) {
  if (result != hipSuccess) {
    std::fprintf(stderr, "%s\n", hipGetErrorString(result));
    std::exit(1);
  }
}

template<class T> static T* allocate(std::size_t count) {
  T* pointer = nullptr;
  check(hipMalloc(&pointer, count * sizeof(T)));
  return pointer;
}

static float next_value(std::uint32_t& seed, float scale) {
  seed = 1664525u * seed + 1013904223u;
  return (static_cast<int>(seed >> 16) - 32768) * scale;
}

static bool different_word(std::uint32_t expected, std::uint32_t value) {
  return expected != value || (expected & 0x7f800000u) == 0x7f800000u;
}

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "--build-info") == 0) {
    std::printf(R"({"synthetic":true,"engine":"gfx1151-hip","mode":"%s"})" "\n",
                SCORE_TEST_AR ? "ar" : "mtp");
    return 0;
  }
  if (argc != 1)
    return 2;

  constexpr std::size_t rows = 2048;
  constexpr std::size_t elements = rows * 24 * 256;
  constexpr std::size_t kv_elements = rows * 2 * 256;
  auto* query = allocate<float>(elements);
  auto* keys = allocate<__half>(kv_elements);
  auto* values = allocate<__half>(kv_elements);
  auto* control = allocate<float>(elements);
  auto* candidate = allocate<float>(elements);
  auto* position = allocate<std::uint32_t>(1);
  check(hipMemset(position, 0, sizeof(*position)));
  std::vector<float> q(elements), a(elements), b(elements);
  std::vector<__half> k(kv_elements), v(kv_elements);
  const auto fill = [&](std::uint32_t pattern) {
    std::uint32_t seed = 11119u + pattern * 781u;
    for (auto& sample : q)
      sample = next_value(seed, pattern == 1 ? 0x1p-10f : 0x1p-17f);
    for (std::size_t i = 0; i < kv_elements; ++i) {
      k[i] = __float2half(next_value(seed, pattern == 1 ? 0x1p-13f : 0x1p-16f));
      v[i] = __float2half(pattern == 2 && i % 17 == 0 ? 0.0f : next_value(seed, 0x1p-16f));
    }
    check(hipMemcpy(query, q.data(), elements * sizeof(float), hipMemcpyHostToDevice));
    check(hipMemcpy(keys, k.data(), kv_elements * sizeof(__half), hipMemcpyHostToDevice));
    check(hipMemcpy(values, v.data(), kv_elements * sizeof(__half), hipMemcpyHostToDevice));
  };
  for (std::uint32_t pattern = 0; pattern < 3; ++pattern) {
    fill(pattern);
    check(hipMemset(control, 0xff, elements * sizeof(float)));
    check(hipMemset(candidate, 0xff, elements * sizeof(float)));
    hipLaunchKernelGGL(SCORE_CONTROL, dim3(6, rows), dim3(256), 0,
        nullptr, query, keys, values, control, position);
    check(hipGetLastError());
    hipLaunchKernelGGL(SCORE_CANDIDATE, dim3(6, rows), dim3(256), 0,
        nullptr, query, keys, values, candidate, position);
    check(hipGetLastError());
    check(hipMemcpy(a.data(), control, elements * sizeof(float), hipMemcpyDeviceToHost));
    check(hipMemcpy(b.data(), candidate, elements * sizeof(float), hipMemcpyDeviceToHost));
    std::size_t differences = 0;
    for (std::size_t i = 0; i < elements; ++i) {
      const auto expected = std::bit_cast<std::uint32_t>(a[i]);
      const auto actual = std::bit_cast<std::uint32_t>(b[i]);
      differences += different_word(expected, actual);
    }
    std::printf("{\"pattern\":%u,\"rows\":%zu,\"words\":%zu,\"differences\":%zu}\n",
                pattern, rows, elements, differences);
    if (differences)
      return 1;
    if (pattern == 0) {
      const auto baseline = std::bit_cast<std::uint32_t>(a[elements / 2]);
      if (!different_word(baseline, baseline ^ 1u) || different_word(baseline, baseline))
        return 1;
      std::puts(R"({"negative_control":"one_bit_corruption","detected":true})");
    }
  }
  // All three patterns must pass before any measurements.
  fill(0);
  hipEvent_t begin, end;
  check(hipEventCreate(&begin));
  check(hipEventCreate(&end));
  constexpr unsigned repetitions = 4;
  float samples[repetitions * 4]{};
  for (unsigned trial = 0; trial < repetitions * 4; ++trial) {
    check(hipEventRecord(begin, nullptr));
    if (trial % 4 == 0 || trial % 4 == 3)
      hipLaunchKernelGGL(SCORE_CONTROL, dim3(6, rows),
          dim3(256), 0, nullptr, query, keys, values, control, position);
    else
      hipLaunchKernelGGL(SCORE_CANDIDATE, dim3(6, rows),
          dim3(256), 0, nullptr, query, keys, values, candidate, position);
    check(hipGetLastError());
    check(hipEventRecord(end, nullptr));
    check(hipEventSynchronize(end));
    check(hipEventElapsedTime(&samples[trial], begin, end));
    if (samples[trial] <= 0.0f)
      return 1;
  }
  check(hipEventDestroy(begin));
  check(hipEventDestroy(end));
  std::fputs("{\"abba_ms\":[", stdout);
  for (unsigned trial = 0; trial < repetitions * 4; ++trial) {
    std::printf("%s%.6f", trial ? "," : "", samples[trial]);
  }
  std::puts("]}");
  for (void* pointer : {static_cast<void*>(query), static_cast<void*>(keys),
                        static_cast<void*>(values), static_cast<void*>(control),
                        static_cast<void*>(candidate), static_cast<void*>(position)})
    check(hipFree(pointer));
}
