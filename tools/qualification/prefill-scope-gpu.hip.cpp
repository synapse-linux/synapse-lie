// SPDX-License-Identifier: MIT
// Tiny integer copy/kernel scope oracle, not inference or a performance test.
#include "prefill-scope-gpu.h"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
namespace {
constexpr unsigned elements = 257; // Real tail after four complete blocks.
std::uint32_t *input, *output;
hipStream_t stream;
__global__ void PrefillScopeKernel(const std::uint32_t *a, std::uint32_t *b,
                                  std::uint32_t frontier) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elements) b[i] = (a[i] ^ frontier) + 0x13579u;
}
__global__ void OutsideScopeKernel(const std::uint32_t *a, std::uint32_t *b,
                                  std::uint32_t frontier) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elements) b[i] = (a[i] + frontier) ^ 0x2468au;
}
int checked(hipError_t status, const char *call) {
    if (status == hipSuccess) return 0;
    std::fprintf(stderr, "Synthetic scope HIP failure: %s: %s\n", call,
                 hipGetErrorString(status));
    return 1;
}
}
extern "C" int lie_diag_scope_gpu_open(void) {
    if (checked(hipSetDevice(0), "hipSetDevice") ||
        checked(hipStreamCreate(&stream), "hipStreamCreate") ||
        checked(hipMalloc(&input, elements * sizeof(*input)), "hipMalloc input") ||
        checked(hipMalloc(&output, elements * sizeof(*output)), "hipMalloc output"))
        return 1;
    return 0;
}
extern "C" int lie_diag_scope_gpu_step(std::uint32_t frontier, bool inside) {
    std::uint32_t a[elements], b[elements];
    for (unsigned i = 0; i < elements; ++i) a[i] = i * 7919u + frontier * 17u;
    if (checked(hipMemcpyAsync(input, a, sizeof(a), hipMemcpyHostToDevice, stream), "H2D")) return 1;
    if (inside) hipLaunchKernelGGL(PrefillScopeKernel, dim3(5), dim3(64), 0, stream, input, output, frontier);
    else hipLaunchKernelGGL(OutsideScopeKernel, dim3(5), dim3(64), 0, stream, input, output, frontier);
    if (checked(hipGetLastError(), "kernel") ||
        checked(hipMemcpyAsync(b, output, sizeof(b), hipMemcpyDeviceToHost, stream), "D2H") ||
        checked(hipStreamSynchronize(stream), "fixture readback")) return 1;
    for (unsigned i = 0; i < elements; ++i) {
        const std::uint32_t expected = inside ? (a[i] ^ frontier) + 0x13579u :
                                               (a[i] + frontier) ^ 0x2468au;
        if (b[i] != expected) {
            std::fprintf(stderr, "Synthetic scope mismatch: context=%u inside=%d index=%u got=%u expected=%u\n",
                         frontier, inside, i, b[i], expected);
            return 1;
        }
    }
    std::printf("{\"event\":\"scope_array\",\"context\":%u,\"inside\":%s,\"elements\":%u,\"exact\":true,\"values\":[",
                frontier, inside ? "true" : "false", elements);
    for (unsigned i = 0; i < elements; ++i) std::printf("%s%u", i ? "," : "", b[i]);
    std::puts("]}");
    return 0;
}
extern "C" int lie_diag_scope_gpu_close(void) {
    int result = 0;
    if (output) result |= checked(hipFree(output), "hipFree output");
    if (input) result |= checked(hipFree(input), "hipFree input");
    if (stream) result |= checked(hipStreamDestroy(stream), "hipStreamDestroy");
    output = input = nullptr; stream = nullptr;
    return result;
}
