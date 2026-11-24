// SPDX-License-Identifier: MIT
// Known-work instrumentation control. No model path or throughput benchmark.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>

constexpr unsigned threads = 16384, block_threads = 256, guards = 32;
constexpr unsigned iterations = 256, repetitions = 10, shared_words = 8192;
constexpr std::uint32_t sentinel = 0xfedcba98u;
static_assert(std::endian::native == std::endian::little);

static void check(hipError_t code, const char *what) {
    if (code != hipSuccess) {
        std::fprintf(stderr, "HIP failure: %s: %s\n", what, hipGetErrorString(code));
        std::exit(2);
    }
}
#define HIP(call) check((call), #call)

__host__ __device__ static std::uint32_t mix(std::uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

extern "C" __global__ __launch_bounds__(block_threads)
void lie_resource_wave_probe(std::uint32_t *out, std::uint32_t salt) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    out[id] = mix(id ^ salt);
}

// One machine-code body for all three LDS address patterns. Each wave owns
// 1024 words; stride32 addresses distinct words, not a same-address broadcast.
extern "C" __global__ __launch_bounds__(block_threads)
void lie_resource_lds_probe(std::uint32_t *out, unsigned stride,
                            std::uint32_t salt) {
    __shared__ std::uint32_t data[shared_words];
    const unsigned tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
    const std::uint32_t seed = salt ^ (blockIdx.x * 0x9e3779b9u);
    for (unsigned i = tid; i < shared_words; i += block_threads)
        data[i] = mix(i ^ seed);
    __syncthreads();
    std::uint32_t sum = 0;
#pragma unroll 1
    for (unsigned i = 0; i < iterations; ++i) {
        // A compiler memory fence keeps repeated reads observable without
        // lowering a volatile generic pointer through the FLAT address space.
        // It emits no GPU synchronization instruction. Verify the final ISA.
        asm volatile("" ::: "memory");
        sum += data[wave * 1024 + lane * stride + ((i + salt) % 32)];
    }
    out[blockIdx.x * blockDim.x + tid] = sum;
}

static unsigned parse_mode(const char *s) {
    if (!std::strcmp(s, "waves")) return 99;
    if (!std::strcmp(s, "contiguous")) return 1;
    if (!std::strcmp(s, "conflict")) return 32;
    if (!std::strcmp(s, "broadcast")) return 0;
    return 100;
}

static std::uint32_t expected(unsigned id, unsigned stride, std::uint32_t salt) {
    if (stride == 99) return mix(id ^ salt);
    const unsigned base = ((id % block_threads) / 32) * 1024 + (id % 32) * stride;
    const auto seed = salt ^ ((id / block_threads) * 0x9e3779b9u);
    // Independent closed form: eight complete cycles of the 32-word sequence.
    std::uint32_t sum = 0;
    for (unsigned j = 0; j < 32; ++j) sum += mix((base + j) ^ seed);
    return sum * (iterations / 32);
}

int main(int argc, char **argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--build-info")) {
        std::puts("{\"operator\":\"lds-resource-probe\",\"synthetic\":true,"
                  "\"model_inference\":false,\"threads\":16384,\"block_threads\":256,"
                  "\"expected_waves\":512,\"iterations\":256,\"repetitions\":10,"
                  "\"shared_bytes\":32768,\"optional_host_gap_ms\":200,\"host_gap_before_rep\":5,"
                  "\"archive\":\"little-endian-u32-full-guards-v1\"}");
        return 0;
    }
    if ((argc != 3 && argc != 4) || parse_mode(argv[1]) == 100 ||
            (argc == 4 && std::strcmp(argv[3], "gap200"))) {
        std::fputs("Usage: lds-resource-probe waves|contiguous|conflict|broadcast OUTPUT [gap200]\n", stderr);
        return 2;
    }
    const unsigned stride = parse_mode(argv[1]);
    const bool gap = argc == 4;
    FILE *archive = std::fopen(argv[2], "wbx");
    if (!archive) { std::perror("Cannot create output archive"); return 2; }
    hipDeviceProp_t props{};
    HIP(hipGetDeviceProperties(&props, 0));
    if (std::strncmp(props.gcnArchName, "gfx1151", 7) || props.warpSize != 32) {
        std::fputs("Expected gfx1151 wave32\n", stderr); std::fclose(archive); return 2;
    }
    std::vector<std::uint32_t> out(threads + 2 * guards, sentinel);
    std::uint32_t *device = nullptr;
    HIP(hipMalloc(&device, out.size() * sizeof(std::uint32_t)));
    std::printf("{\"event\":\"geometry\",\"mode\":\"%s\",\"stride\":%u,"
                "\"threads\":%u,\"block_threads\":%u,\"expected_waves\":512,"
                "\"iterations\":%u,\"repetitions\":%u,\"wave_size\":%d,"
                "\"shared_bytes\":%u,\"hip_multiProcessorCount\":%d,\"host_gap_ms\":%u,"
                "\"host_gap_before_rep\":5}\n",
                argv[1], stride, threads, block_threads, iterations, repetitions,
                props.warpSize, stride == 99 ? 0u : shared_words * 4,
                props.multiProcessorCount, gap ? 200u : 0u);
    bool valid = true;
    for (unsigned rep = 0; rep < repetitions; ++rep) {
        // A bounded host-only idle interval tests counter persistence. The
        // preceding copy/check completed; this does not alter device code,
        // clocks, power policy or the output oracle.
        if (gap && rep == 5) {
            timespec remaining{0, 200000000};
            while (nanosleep(&remaining, &remaining)) {
                if (errno != EINTR) {
                    std::perror("Host gap failed"); valid = false; break;
                }
            }
            if (!valid) break;
        }
        const std::uint32_t salt = 0x1f2e3d4cu + rep;
        std::fill(out.begin(), out.end(), sentinel);
        HIP(hipMemcpy(device, out.data(), out.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice));
        if (stride == 99)
            hipLaunchKernelGGL(lie_resource_wave_probe, dim3(threads / block_threads),
                              dim3(block_threads), 0, 0, device + guards, salt);
        else
            hipLaunchKernelGGL(lie_resource_lds_probe, dim3(threads / block_threads),
                              dim3(block_threads), 0, 0, device + guards, stride, salt);
        HIP(hipGetLastError());
        HIP(hipDeviceSynchronize());
        HIP(hipMemcpy(out.data(), device, out.size() * sizeof(std::uint32_t), hipMemcpyDeviceToHost));
        // Retain the full observed array before any assertion, including failures.
        if (std::fwrite(out.data(), sizeof(std::uint32_t), out.size(), archive) != out.size() ||
            std::fflush(archive)) { std::fputs("Archive write failed\n", stderr); valid = false; break; }
        for (unsigned i = 0; i < out.size(); ++i) {
            const auto want = i < guards || i >= guards + threads ? sentinel : expected(i - guards, stride, salt);
            if (out[i] != want) {
                std::fprintf(stderr, "Output mismatch: rep %u word %u actual %u expected %u\n", rep, i, out[i], want);
                valid = false; break;
            }
        }
        std::printf("{\"event\":\"check\",\"mode\":\"%s\",\"rep\":%u,"
                    "\"output_words\":%u,\"guard_words\":%u,\"exact\":%s}\n",
                    argv[1], rep, threads, 2 * guards, valid ? "true" : "false");
        std::fflush(stdout);
        if (!valid) break;
    }
    HIP(hipFree(device));
    if (std::fclose(archive)) valid = false;
    return valid ? 0 : 2;
}
