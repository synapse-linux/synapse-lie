// SPDX-License-Identifier: MIT
// Compare actual retained provider singleton/multi-row F16 router kernels.
// Synthetic numerical gate only; no model execution or throughput claim.
#include "lie/hip_qwen_small.h"
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
constexpr unsigned M = 513, K = 2560, MaxRows = 8, Guard = 16;
constexpr float Canary = -83.125f;
void check(hipError_t status) {
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
struct Resources {
  std::vector<void*> buffers;
  hipStream_t stream = nullptr;
  hipGraph_t graph = nullptr;
  hipGraphExec_t executable = nullptr;
  template<class T> T* take(std::size_t count) {
    void* buffer = nullptr;
    check(hipMalloc(&buffer, count * sizeof(T)));
    buffers.push_back(buffer);
    return static_cast<T*>(buffer);
  }
  bool close_graph() {
    bool ok = true;
    if (executable) { ok = hipGraphExecDestroy(executable) == hipSuccess; executable = nullptr; }
    if (graph) { ok = hipGraphDestroy(graph) == hipSuccess && ok; graph = nullptr; }
    return ok;
  }
  bool close() {
    bool ok = hipDeviceSynchronize() == hipSuccess;
    ok = close_graph() && ok;
    if (stream) ok = hipStreamDestroy(stream) == hipSuccess && ok;
    for (void* buffer : buffers) ok = hipFree(buffer) == hipSuccess && ok;
    return ok;
  }
};
template<class T> void put(T* device, const std::vector<T>& host) {
  check(hipMemcpy(device, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice));
}
template<class T> std::vector<T> get(T* device, std::size_t count) {
  std::vector<T> host(count);
  check(hipMemcpy(host.data(), device, count * sizeof(T), hipMemcpyDeviceToHost));
  return host;
}
std::uint32_t random(std::uint32_t& value) {
  value ^= value << 13; value ^= value >> 17; value ^= value << 5;
  return value;
}
std::size_t differences(const std::vector<float>& a, const std::vector<float>& b) {
  require(a.size() == b.size(), "Output length mismatch");
  std::size_t different = 0;
  for (std::size_t i = 0; i < a.size(); ++i)
    different += std::bit_cast<std::uint32_t>(a[i]) != std::bit_cast<std::uint32_t>(b[i]);
  return different;
}
double half(std::uint16_t bits) {
  const auto exponent = (bits >> 10) & 31, fraction = bits & 1023;
  const double value = exponent ? std::ldexp(1.0 + fraction / 1024.0, int(exponent) - 15)
                                : std::ldexp(double(fraction), -24);
  return bits & 0x8000 ? -value : value;
}
void launch(bool grouped, const std::uint16_t* w, const float* x,
            float* y, unsigned rows, hipStream_t stream) {
  if (grouped) {
    require(lie_hip_qwen_small_gemm(w, 1, x, y, rows, M, K, stream), "Grouped router refused");
  } else {
    for (unsigned row = 0; row < rows; ++row)
      require(lie_hip_qwen_small_gemm(w, 1, x + row * K, y + row * M,
                                    1, M, K, stream), "Scalar router refused");
  }
  check(hipGetLastError());
}
void retain(std::FILE* file, unsigned pattern, unsigned rows, unsigned graph,
            const std::vector<float>& a, const std::vector<float>& b) {
  const std::uint32_t header[5] = {pattern, rows, graph, 0, static_cast<std::uint32_t>(a.size())};
  require(std::fwrite(header, sizeof(header), 1, file) == 1 &&
          std::fwrite(a.data(), sizeof(float), a.size(), file) == a.size() &&
          std::fwrite(b.data(), sizeof(float), b.size(), file) == b.size(), "Output retention failed");
}
}

int main(int argc, char** argv) {
  if (argc == 2 && !std::strcmp(argv[1], "--build-info")) {
    std::puts("{\"synthetic\":true,\"target\":\"gfx1151\",\"operator\":\"router-rows\",\"model_inference\":false}");
    return 0;
  }
  if (argc != 3 || std::strcmp(argv[1], "--qualify")) return 2;
  std::FILE* output = std::fopen(argv[2], "wbx");
  if (!output) return 2;
  Resources resources;
  unsigned cases = 0, failed = 0, graph_cases = 0;
  bool complete = false, detector = false, immutable = true;
  try {
    resources.buffers.reserve(4);
    hipDeviceProp_t properties{};
    check(hipGetDeviceProperties(&properties, 0));
    require(!std::strncmp(properties.gcnArchName, "gfx1151", 7) && properties.warpSize == 32,
            "Unexpected target architecture");
    auto* weights = resources.take<std::uint16_t>(M * K + 2 * Guard);
    auto* input = resources.take<float>(MaxRows * K + 2 * Guard);
    auto* scalar = resources.take<float>(MaxRows * M + 2 * Guard);
    auto* grouped = resources.take<float>(MaxRows * M + 2 * Guard);
    check(hipStreamCreateWithFlags(&resources.stream, hipStreamNonBlocking));
    std::vector<std::uint16_t> w(M * K + 2 * Guard);
    std::vector<float> x(MaxRows * K + 2 * Guard);
    const std::vector<float> blank(MaxRows * M + 2 * Guard, Canary);
    for (unsigned pattern = 0; pattern < 12; ++pattern) {
      std::uint32_t seed = 0x54a817u + pattern;
      for (std::size_t i = 0; i < w.size(); ++i) {
        const auto q = random(seed);
        w[i] = std::uint16_t((q & 0x8000) | ((8 + q % 16) << 10) | (q & 1023));
        if (pattern == 0) w[i] = 0;
        if (pattern == 4) w[i] = std::uint16_t((q & 0x8000) | (1 + (q & 1023)));
        if (pattern == 8) w[i] = std::uint16_t((q & 0x8000) | 0x3c00);
      }
      for (std::size_t i = 0; i < x.size(); ++i) {
        const auto q = random(seed);
        float value = std::bit_cast<float>((q & 0x80000000) | ((115 + q % 24) << 23) | (q & 0x7fffff));
        if (pattern == 1) value = float(int(i % 127) - 63) * 0.125f;
        if (pattern == 2 && i % 17) value = 0;
        if (pattern == 3) value = (i % 2 ? -1.0f : 1.0f) * 32768;
        if (pattern == 5) value = std::bit_cast<float>((q & 0x80000000) | (1 + q % 0x7fffff));
        if (pattern == 6) value = float(int(i % 19) - 9) * 0.0009765625f;
        if (pattern == 7) value = std::copysign(0.0f, value);
        if (pattern == 9) value = (i % 2 ? -1.0f : 1.0f) * 1e15f;
        if (pattern == 10) value = i % 5 ? 1.0f : 1e-6f;
        x[i] = value;
      }
      put(weights, w); put(input, x);
      for (unsigned rows = 2; rows <= MaxRows; ++rows) {
        put(scalar, blank); put(grouped, blank);
        launch(false, weights + Guard, input + Guard, scalar + Guard, rows, resources.stream);
        launch(true, weights + Guard, input + Guard, grouped + Guard, rows, resources.stream);
        check(hipStreamSynchronize(resources.stream));
        const auto a = get(scalar, blank.size()), b = get(grouped, blank.size());
        const auto different = differences(a, b);
        bool guards = true, finite = true;
        for (std::size_t i = 0; i < a.size(); ++i) {
          if (i < Guard || i >= Guard + rows * M) guards &= a[i] == Canary && b[i] == Canary;
          else finite &= std::isfinite(a[i]) && std::isfinite(b[i]);
        }
        unsigned oracle_failed = 0;
        for (unsigned row = 0; row < rows; ++row) for (unsigned column : {0u, 1u, 256u, 512u}) {
          double sum = 0, magnitude = 0;
          for (unsigned k = 0; k < K; ++k) {
            const double term = half(w[Guard + column * K + k]) * x[Guard + row * K + k];
            sum += term; magnitude += std::abs(term);
          }
          oracle_failed += std::abs(double(b[Guard + row * M + column]) - sum) > magnitude * 8e-6 + 1e-10;
        }
        retain(output, pattern, rows, 0, a, b);
        if (!detector) {
          auto bad = b; bad[Guard] = std::bit_cast<float>(std::bit_cast<std::uint32_t>(bad[Guard]) ^ 1u);
          detector = differences(a, bad) != different;
        }
        ++cases; failed += different != 0 || !guards || !finite || oracle_failed != 0;
        std::printf("{\"op\":\"numeric\",\"pattern\":%u,\"rows\":%u,\"different_bits\":%zu,\"guards\":%s,\"finite\":%s,\"fp64_failed\":%u}\n",
                    pattern, rows, different, guards ? "true" : "false", finite ? "true" : "false", oracle_failed);
      }
      immutable &= get(weights, w.size()) == w && differences(get(input, x.size()), x) == 0;
    }
    for (unsigned rows = 2; rows <= MaxRows; ++rows) {
      put(scalar, blank); put(grouped, blank);
      check(hipStreamBeginCapture(resources.stream, hipStreamCaptureModeThreadLocal));
      launch(false, weights + Guard, input + Guard, scalar + Guard, rows, resources.stream);
      launch(true, weights + Guard, input + Guard, grouped + Guard, rows, resources.stream);
      check(hipStreamEndCapture(resources.stream, &resources.graph));
      check(hipGraphInstantiate(&resources.executable, resources.graph, nullptr, nullptr, 0));
      for (unsigned replay = 0; replay < 3; ++replay) check(hipGraphLaunch(resources.executable, resources.stream));
      check(hipStreamSynchronize(resources.stream));
      const auto a = get(scalar, blank.size()), b = get(grouped, blank.size());
      const auto different = differences(a, b);
      bool guards = true, finite = true;
      for (std::size_t i = 0; i < a.size(); ++i) {
        if (i < Guard || i >= Guard + rows * M) guards &= a[i] == Canary && b[i] == Canary;
        else finite &= std::isfinite(a[i]) && std::isfinite(b[i]);
      }
      retain(output, 12, rows, 1, a, b);
      ++graph_cases; failed += different != 0 || !guards || !finite;
      std::printf("{\"op\":\"graph\",\"rows\":%u,\"different_bits\":%zu,\"guards\":%s,\"finite\":%s}\n",
                  rows, different, guards ? "true" : "false", finite ? "true" : "false");
      require(resources.close_graph(), "Graph retirement failed");
    }
    immutable &= get(weights, w.size()) == w && differences(get(input, x.size()), x) == 0;
    complete = true;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "Router row qualification: %s\n", error.what());
  }
  const bool saved = std::fclose(output) == 0, retired = resources.close();
  const bool passed = saved && retired && complete && cases == 84 && graph_cases == 7 && failed == 0 && detector && immutable;
  std::printf("{\"synthetic\":true,\"model_inference\":false,\"complete\":%s,\"cases\":%u,\"graph_cases\":%u,\"failed_cases\":%u,\"detector_verified\":%s,\"inputs_unchanged\":%s,\"retired\":%s,\"passed\":%s}\n",
              complete ? "true" : "false", cases, graph_cases, failed, detector ? "true" : "false",
              immutable ? "true" : "false", retired ? "true" : "false", passed ? "true" : "false");
  return passed ? 0 : 1;
}
