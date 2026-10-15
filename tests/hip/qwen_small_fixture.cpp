// SPDX-License-Identifier: MIT
// Numerical extraction witness, not inference or a throughput benchmark.
#include "lie/hip_qwen_small.h"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace original = gufo::models::qwen38_flash_next::rocm;
static void check(hipError_t code) {
  if (code != hipSuccess) throw std::runtime_error(hipGetErrorString(code));
}
struct Buffer {
  void* ptr = nullptr;
  explicit Buffer(std::size_t bytes) { check(hipMalloc(&ptr, bytes)); }
  ~Buffer() { if (ptr) hipFree(ptr); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};
struct Stream {
  hipStream_t value = nullptr;
  Stream() { check(hipStreamCreate(&value)); }
  ~Stream() { hipStreamDestroy(value); }
};
struct Graph {
  hipGraph_t graph = nullptr;
  hipGraphExec_t exec = nullptr;
  ~Graph() { if (exec) hipGraphExecDestroy(exec); if (graph) hipGraphDestroy(graph); }
};
static float sample(std::uint32_t& state) {
  state = state * 1664525u + 1013904223u;
  // Exactly represented finite inputs. Both implementations read these bytes.
  return static_cast<float>(static_cast<int>((state >> 16) & 2047u) - 1024) / 1024.0f;
}
static std::uint64_t fingerprint(const std::vector<float>& data) {
  std::uint64_t h = UINT64_C(14695981039346656037);
  for (float f : data) {
    auto bits = std::bit_cast<std::uint32_t>(f);
    for (unsigned i = 0; i < 4; ++i) { h ^= (bits >> (8 * i)) & 255u; h *= UINT64_C(1099511628211); }
  }
  return h;  // Diagnostic only; frozen artifacts use SHA256 externally.
}
static void run_case(std::uint32_t type, std::uint32_t rows, std::uint32_t m,
                     std::uint32_t k, bool graph_mode, unsigned index) {
  const auto weight_count = std::size_t(m) * k;
  const auto out_count = std::size_t(rows) * m;
  std::uint32_t seed = 0x81475329u ^ type ^ rows ^ m ^ k;
  std::vector<float> x(std::size_t(rows) * k), ref(out_count), got(out_count);
  for (auto& f : x) f = sample(seed);
  const std::size_t element_bytes = type == 0 ? 4 : 2;
  std::vector<std::uint8_t> weights(weight_count * element_bytes);
  for (std::size_t i = 0; i < weight_count; ++i) {
    const float f = sample(seed);
    if (type == 0) std::memcpy(weights.data() + i * 4, &f, 4);
    else {
      const std::uint16_t bits = type == 1 ? std::bit_cast<std::uint16_t>(__float2half(f))
                                         : std::uint16_t(std::bit_cast<std::uint32_t>(f) >> 16);
      std::memcpy(weights.data() + i * 2, &bits, 2);
    }
  }
  Stream stream;
  Buffer dw(weights.size()), dx(x.size() * sizeof(float)), dr(out_count * sizeof(float)),
         dc(out_count * sizeof(float));
  check(hipMemcpy(dw.ptr, weights.data(), weights.size(), hipMemcpyHostToDevice));
  check(hipMemcpy(dx.ptr, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
  check(hipMemset(dr.ptr, 0xff, out_count * sizeof(float)));
  check(hipMemset(dc.ptr, 0xff, out_count * sizeof(float)));
  auto launch = [&] {
    original::SmallGemm(dw.ptr, static_cast<original::WeightType>(type),
        static_cast<float*>(dx.ptr), static_cast<float*>(dr.ptr), rows, m, k, stream.value);
    if (!lie_hip_qwen_small_gemm(dw.ptr, type, static_cast<float*>(dx.ptr),
        static_cast<float*>(dc.ptr), rows, m, k, stream.value))
      throw std::runtime_error("owned binding refused a supported case");
  };
  if (graph_mode) {
    Graph graph;
    check(hipStreamBeginCapture(stream.value, hipStreamCaptureModeThreadLocal));
    launch();
    check(hipStreamEndCapture(stream.value, &graph.graph));
    check(hipGraphInstantiate(&graph.exec, graph.graph, nullptr, nullptr, 0));
    check(hipGraphLaunch(graph.exec, stream.value));
    check(hipStreamSynchronize(stream.value));
    // Replay once with changed activation bytes; neither path captures input data.
    for (auto& f : x) f = sample(seed);
    check(hipMemcpy(dx.ptr, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
    check(hipMemset(dr.ptr, 0xff, out_count * sizeof(float)));
    check(hipMemset(dc.ptr, 0xff, out_count * sizeof(float)));
    check(hipGraphLaunch(graph.exec, stream.value));
    check(hipStreamSynchronize(stream.value));
  } else {
    launch();
    check(hipGetLastError());
    check(hipStreamSynchronize(stream.value));
  }
  check(hipMemcpy(ref.data(), dr.ptr, out_count * sizeof(float), hipMemcpyDeviceToHost));
  check(hipMemcpy(got.data(), dc.ptr, out_count * sizeof(float), hipMemcpyDeviceToHost));
  std::size_t mismatches = 0, nonfinite = 0, first = out_count;
  for (std::size_t i = 0; i < out_count; ++i) {
    nonfinite += !std::isfinite(ref[i]) || !std::isfinite(got[i]);
    if (std::bit_cast<std::uint32_t>(ref[i]) != std::bit_cast<std::uint32_t>(got[i])) {
      ++mismatches;
      if (first == out_count) first = i;
    }
  }
  std::printf("{\"case\":%u,\"type\":%u,\"rows\":%u,\"m\":%u,\"k\":%u,"
      "\"graph\":%s,\"elements\":%zu,\"mismatches\":%zu,\"nonfinite\":%zu,"
      "\"reference_fnv64\":\"%016llx\",\"candidate_fnv64\":\"%016llx\"}\n",
      index, type, rows, m, k, graph_mode ? "true" : "false", out_count, mismatches,
      nonfinite, (unsigned long long)fingerprint(ref), (unsigned long long)fingerprint(got));
  std::fflush(stdout);
  if (mismatches || nonfinite) {
    if (first < out_count) std::fprintf(stderr, "First mismatch: index=%zu original=%08x owned=%08x\n",
        first, std::bit_cast<std::uint32_t>(ref[first]), std::bit_cast<std::uint32_t>(got[first]));
    throw std::runtime_error("numerical extraction mismatch");
  }
}
int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "--build-info") == 0) {
    std::puts("{\"fixture\":\"qwen-small-extraction-v1\",\"target\":\"gfx1151\",\"cases\":130,\"performance\":false}");
    return 0;  // No HIP runtime call in the masked preflight.
  }
  if (argc != 1) { std::fputs("Unsupported argument\n", stderr); return 2; }
  try {
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    if (std::string(prop.gcnArchName).find("gfx1151") != 0 || prop.warpSize != 32)
      throw std::runtime_error("fixture requires gfx1151 with wave32");
    std::puts("{\"device\":\"gfx1151\",\"wave_size\":32}");
    unsigned count = 0;
    const std::uint32_t widths[] = {1,2,3,4,5,6,7,8,9,16,17};
    const std::uint32_t shapes[][2] = {{1,1},{4,128},{67,257}};
    for (std::uint32_t type : {0u,1u,30u})
      for (auto& shape : shapes)
        for (auto rows : widths) {
          run_case(type, rows, shape[0], shape[1], false, ++count);
          if (rows == 1 || rows == 9 || rows == 17)
            run_case(type, rows, shape[0], shape[1], true, ++count);
        }
    for (auto& shape : {std::pair{10240u,320u}, std::pair{320u,10240u}})
      for (bool capture : {false,true})
        run_case(1, 1, shape.first, shape.second, capture, ++count);
    if (count != 130) throw std::runtime_error("case inventory differs");
    std::printf("{\"passed\":true,\"cases\":%u,\"performance\":false}\n", count);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Fixture failed: %s\n", e.what()); return 1;
  }
}
