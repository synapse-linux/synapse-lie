// SPDX-License-Identifier: MIT
// HIP operator check. Synthetic inputs only, no model or serving claims.
#include <hip/hip_runtime.h>
#include "lie/hip_qwen_vector.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr int k = 6144, m = 2560, blocks = k / 32, guard = 32;
struct Weight { uint16_t scale; int8_t qs[32]; };
struct alignas(4) Input { uint16_t scale, sum; int8_t qs[32]; };
static_assert(sizeof(Weight) == 34 && sizeof(Input) == 36);

void require(bool ok, const char* text) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", text);
        std::exit(1);
    }
}
void checked(hipError_t rc) { require(rc == hipSuccess, hipGetErrorString(rc)); }

uint32_t draw() {
    static uint32_t s = 69;
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

template<class T>
void upload(T* dst, std::vector<T>& src, unsigned pattern) {
    constexpr uint16_t special[] = {0, 0x8000, 1, 0x8001, 0x3ff, 0x400, 0x7bff, 0xfbff};
    for (auto& x : src) {
        x = {};
        x.scale = pattern == 0 ? uint16_t(0x1400 + draw()%0x2000)
                : pattern == 1 ? special[draw()%8]
                : pattern == 2 ? uint16_t(0x3c00)
                : uint16_t(draw()%0x7c00);
        if (pattern == 3) x.scale |= (draw() & 0x8000);
        for (auto& v : x.qs)
            v = pattern == 2 ? -128 : int(draw()%256)-128;
    }
    checked(hipMemcpy(dst, src.data(), src.size()*sizeof(T), hipMemcpyHostToDevice));
}
template<class T>
void verify_input(const T* ptr, const std::vector<T>& src) {
    std::vector<T> copy(src.size());
    checked(hipMemcpy(copy.data(), ptr, src.size()*sizeof(T), hipMemcpyDeviceToHost));
    require(!std::memcmp(src.data(), copy.data(), src.size()*sizeof(T)), "input mutation");
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--build-info")) {
        std::puts("{\"operator\":\"q8-output-6144-2560\",\"synthetic\":true}");
        return 0;
    }
    require(argc == 1, "unexpected argument");
    hipDeviceProp_t device{};
    checked(hipGetDeviceProperties(&device, 0));
    require(!std::strncmp(device.gcnArchName, "gfx1151", 7) && device.warpSize == 32,
            "requires gfx1151 wave32");
    std::vector<Weight> w(m*blocks);
    std::vector<Input> x(16*blocks);
    Weight* weights = nullptr;
    Input* input = nullptr;
    float* dest = nullptr;
    checked(hipMalloc(&weights, w.size()*sizeof(Weight)));
    checked(hipMalloc(&input, x.size()*sizeof(Input)));
    checked(hipMalloc(&dest, (16*m+2*guard)*sizeof(float)));
    const auto run = [&](int arm, unsigned n) {
        lie_qwen_dense_request r{LIE_GGUF_Q8_0, k, m, n, false, 0};
        float* out = dest+guard;
        if (!arm) {
            for (unsigned i = 0; i < n; i += 8)
                require(!lie_hip_qwen_q8_vector(weights, nullptr, input+i*blocks, out+i*m,
                                                 m, std::min(n-i, 8u), k, nullptr), "vector");
        } else {
            auto project = arm == 1 ? lie_hip_qwen_q8_target_output :
                                      lie_hip_qwen_q8_target_output_biased;
            require(!project(weights, input, out, &r, nullptr), "matrix");
        }
    };
    for (unsigned pattern : {1u, 2u, 3u, 0u}) {
        upload(weights, w, pattern);
        upload(input, x, pattern);
        for (unsigned n = 9; n <= 16; ++n) {
            std::vector<float> reference;
            for (int arm = 0; arm < 3; ++arm) {
                std::vector<float> out(n*m+guard*2);
                const unsigned char marker = 0xfa + arm;
                checked(hipMemset(dest, marker, out.size()*sizeof(float)));
                run(arm, n);
                checked(hipMemcpy(out.data(), dest, out.size()*sizeof(float), hipMemcpyDeviceToHost));
                const auto* raw = reinterpret_cast<const unsigned char*>(out.data());
                for (unsigned i = 0; i < guard*sizeof(float); ++i)
                    require(raw[i] == marker && raw[(guard+n*m)*sizeof(float)+i] == marker,
                            "output guard");
                for (auto i = guard; i < int(guard+n*m); ++i)
                    require(std::isfinite(out[i]), "nonfinite result");
                if (!arm) reference.swap(out);
                else require(!std::memcmp(reference.data()+guard, out.data()+guard, n*m*sizeof(float)),
                             "changed result bits");
            }
            std::printf("{\"pattern\":%u,\"width\":%u,\"matched\":%u}\n", pattern, n, n*m);
        }
        verify_input(weights, w);
        verify_input(input, x);
    }
    hipEvent_t start{}, stop{};
    checked(hipEventCreate(&start));
    checked(hipEventCreate(&stop));
    for (int arm : {0,1,2}) run(arm, 16);
    for (int index = 0; index < 6; ++index) {
        const int order[][3] = {{0,1,2},{2,1,0},{1,2,0},{0,2,1},{2,0,1},{1,0,2}};
        for (int arm : order[index]) {
            checked(hipEventRecord(start, nullptr));
            for (int i = 0; i < 32; ++i) run(arm, 16);
            checked(hipEventRecord(stop, nullptr));
            checked(hipEventSynchronize(stop));
            float ms = 0;
            checked(hipEventElapsedTime(&ms, start, stop));
            require(ms > 0 && std::isfinite(ms), "invalid elapsed time");
            std::printf("{\"order\":%d,\"arm\":%d,\"calls\":32,\"ms\":%.9g}\n", index, arm, ms);
        }
    }
    checked(hipEventDestroy(stop));
    checked(hipEventDestroy(start));
    checked(hipFree(dest));
    checked(hipFree(input));
    checked(hipFree(weights));
}
