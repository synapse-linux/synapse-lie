// SPDX-License-Identifier: MIT
// Synthetic gfx1151 counter controls; never treated as model throughput.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

constexpr unsigned kThreads = 16384;
constexpr unsigned kBlockThreads = 256;
constexpr unsigned kSteps = 32;
constexpr unsigned kRepetitions = 5;
constexpr std::uint32_t kGuard = 0xfedcba98U;

static void Check(hipError_t status, const char* call) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "HIP failure in %s: %s\n", call,
                 hipGetErrorString(status));
    std::exit(2);
  }
}
#define HIP_CHECK(call) Check((call), #call)

extern "C" __global__ __launch_bounds__(kBlockThreads)
void glm53_counter_base(std::uint32_t* out, std::uint32_t salt) {
  const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
  out[id] = id ^ salt;
}

extern "C" __global__ __launch_bounds__(kBlockThreads)
void glm53_counter_valu(std::uint32_t* out, std::uint32_t salt) {
  const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
  std::uint32_t value = id ^ salt;
#pragma unroll
  for (unsigned i = 0; i < kSteps; ++i)
    asm volatile("v_add_u32 %0, 1, %0" : "+v"(value));
  out[id] = value;
}

extern "C" __global__ __launch_bounds__(kBlockThreads)
void glm53_counter_lds(std::uint32_t* out, std::uint32_t salt) {
  const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned self = (threadIdx.x & 31U) * 4U;
  std::uint32_t value = id ^ salt;
#pragma unroll
  for (unsigned i = 0; i < kSteps; ++i)
    value = __builtin_amdgcn_ds_bpermute(self, value + 1U);
  out[id] = value;
}

extern "C" __global__ __launch_bounds__(kBlockThreads)
void glm53_counter_load(const volatile std::uint32_t* input,
                        std::uint32_t* out, std::uint32_t salt) {
  const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
  std::uint32_t value = id ^ salt;
#pragma unroll
  for (unsigned i = 0; i < kSteps; ++i)
    value += input[static_cast<std::size_t>(i) * kThreads + id];
  out[id] = value;
}

int main(int argc, char** argv) {
  if (argc == 2 && !std::strcmp(argv[1], "--build-info")) {
    std::puts("{\"schema\":\"synapse-lie.glm53-counter-probe.v1\","
              "\"architecture\":\"gfx1151\",\"expected_waves\":512,"
              "\"extra_steps\":32,\"repetitions\":5}");
    return 0;
  }
  if (argc != 2 || (std::strcmp(argv[1], "base") &&
                    std::strcmp(argv[1], "valu") &&
                    std::strcmp(argv[1], "lds") &&
                    std::strcmp(argv[1], "load"))) {
    std::fprintf(stderr, "Usage: glm53-counter-probe base|valu|lds|load\n");
    return 2;
  }
  const bool valu = !std::strcmp(argv[1], "valu");
  const bool lds = !std::strcmp(argv[1], "lds");
  const bool load = !std::strcmp(argv[1], "load");
  hipDeviceProp_t props{};
  HIP_CHECK(hipGetDeviceProperties(&props, 0));
  if (std::strncmp(props.gcnArchName, "gfx1151", 7) || props.warpSize != 32) {
    std::fprintf(stderr, "Expected gfx1151, wave32\n");
    return 2;
  }
  constexpr unsigned guard = 32;
  std::vector<std::uint32_t> actual(kThreads + 2 * guard, kGuard);
  std::vector<std::uint32_t> input;
  std::uint32_t* device_out = nullptr;
  std::uint32_t* device_input = nullptr;
  HIP_CHECK(hipMalloc(&device_out, actual.size() * sizeof(std::uint32_t)));
  if (load) {
    input.resize(static_cast<std::size_t>(kThreads) * kSteps);
    for (unsigned step = 0; step < kSteps; ++step)
      for (unsigned id = 0; id < kThreads; ++id)
        input[static_cast<std::size_t>(step) * kThreads + id] =
            (step + 1U) ^ id;
    HIP_CHECK(hipMalloc(&device_input, input.size() * sizeof(std::uint32_t)));
    HIP_CHECK(hipMemcpy(device_input, input.data(),
                        input.size() * sizeof(std::uint32_t),
                        hipMemcpyHostToDevice));
  }
  std::printf("{\"event\":\"geometry\",\"mode\":\"%s\",\"threads\":%u,"
              "\"block_threads\":%u,\"expected_waves\":%u,"
              "\"extra_steps\":%u,\"iterations\":%u}\n",
              argv[1], kThreads, kBlockThreads, kThreads / 32,
              (valu || lds || load) ? kSteps : 0, kRepetitions);
  for (unsigned rep = 0; rep < kRepetitions; ++rep) {
    const std::uint32_t salt = 0x1f2e3d4cU + rep;
    std::fill(actual.begin(), actual.end(), kGuard);
    HIP_CHECK(hipMemcpy(device_out, actual.data(),
                        actual.size() * sizeof(std::uint32_t),
                        hipMemcpyHostToDevice));
    if (valu) {
      hipLaunchKernelGGL(glm53_counter_valu, dim3(kThreads / kBlockThreads),
                         dim3(kBlockThreads), 0, 0, device_out + guard, salt);
    } else if (lds) {
      hipLaunchKernelGGL(glm53_counter_lds, dim3(kThreads / kBlockThreads),
                         dim3(kBlockThreads), 0, 0, device_out + guard, salt);
    } else if (load) {
      hipLaunchKernelGGL(glm53_counter_load, dim3(kThreads / kBlockThreads),
                         dim3(kBlockThreads), 0, 0, device_input,
                         device_out + guard, salt);
    } else {
      hipLaunchKernelGGL(glm53_counter_base, dim3(kThreads / kBlockThreads),
                         dim3(kBlockThreads), 0, 0, device_out + guard, salt);
    }
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(actual.data(), device_out,
                        actual.size() * sizeof(std::uint32_t),
                        hipMemcpyDeviceToHost));
    for (unsigned index = 0; index < actual.size(); ++index) {
      std::uint32_t expected = kGuard;
      if (index >= guard && index < guard + kThreads) {
        const unsigned id = index - guard;
        expected = id ^ salt;
        if (valu || lds) expected += kSteps;
        if (load)
          for (unsigned step = 0; step < kSteps; ++step)
            expected += input[static_cast<std::size_t>(step) * kThreads + id];
      }
      if (actual[index] != expected) {
        std::fprintf(stderr,
                     "Output mismatch: mode=%s rep=%u index=%u got=%u wanted=%u\n",
                     argv[1], rep, index, actual[index], expected);
        return 2;
      }
    }
    std::printf("{\"event\":\"check\",\"mode\":\"%s\",\"rep\":%u,"
                "\"output_words\":%u,\"exact\":true}\n",
                argv[1], rep, kThreads);
    std::fflush(stdout);
  }
  if (device_input) HIP_CHECK(hipFree(device_input));
  HIP_CHECK(hipFree(device_out));
  return 0;
}
