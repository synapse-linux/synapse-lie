// SPDX-License-Identifier: MIT
#include "probe.hpp"
#include "observed.hpp"
static unsigned strategy;
#include "lie/hip_qwen_vector.h"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace lie::qwen_hip::moe_vector;

namespace {
constexpr unsigned Experts = 512, Output = 2560, Input = 640, Padded = 1024;
constexpr unsigned Used = 10, Q8Stride = Padded / 32, Guard = 64;

void check(hipError_t code) {
    if (code != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(code));
        std::exit(2);
    }
}

template<typename T> class Buffer {
public:
    explicit Buffer(size_t size) : size(size) { check(hipMalloc(&data, size * sizeof(T))); }
    ~Buffer() { check(hipFree(data)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void upload(const std::vector<T>& values) const {
        if (values.size() != size) std::exit(3);
        check(hipMemcpy(data, values.data(), size * sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> download(size_t count) const {
        if (count > size) std::exit(3);
        std::vector<T> values(count);
        check(hipMemcpy(values.data(), data, count * sizeof(T), hipMemcpyDeviceToHost));
        return values;
    }
    T* data = nullptr;
    const size_t size;
};

struct Operator {
    unsigned width;
    size_t slots = width * Used;
    Buffer<int32_t> ids{slots};
    Buffer<float> raw{slots * Input}, control{slots * Output + 2 * Guard},
                  candidate{slots * Output + 2 * Guard};
    Buffer<block_q8_1> packed{slots * Q8Stride};

    void quantize(unsigned first, unsigned count, hipStream_t stream) const {
        const lie_qwen_q8_1_view shape{Input, Padded, Input, Input, Input * count, 1, count, 1};
        if (!lie_hip_qwen_quantize_q8_1_enqueue(raw.data + first * Input, packed.data + first * Q8Stride,
                                               &shape, stream))
            std::exit(4);
        check(hipGetLastError());
    }

    void run(bool trim, const block_q2_K* weights, hipStream_t stream) const {
        // Controls 2,3,4,5: same original production kernel against fixed, packed scales, shared sums, both.
        const unsigned variant=trim?strategy-1:0;
        for (unsigned first=0;first<width;first+=8) {
            unsigned rows=std::min(8u,width-first),slot=first*Used;
            quantize(slot,rows*Used,stream);
            float* dst=(trim?candidate.data:control.data)+Guard+slot*Output;
            if(variant)
                check(q2_down_dot_probe(weights,packed.data+slot*Q8Stride,ids.data+slot,dst,rows,
                                         variant,stream));
            else check(q2_down_direct_probe(weights,packed.data+slot*Q8Stride,ids.data+slot,dst,rows,stream));
        }
    }
};

std::vector<int32_t> routes(unsigned width, unsigned pattern, std::mt19937& rng) {
    const unsigned slots = width * Used;
    if (pattern >= 3) return {observed[pattern-3],observed[pattern-3]+slots};
    std::vector<int32_t> ids;
    for (unsigned group = 0; ids.size() < slots; ++group) {
        const unsigned copies = pattern == 0 ? 1u : pattern == 1 ?
            (group % 5 < 2 ? 3u : group % 5 < 4 ? 2u : 1u) : 7u;
        for (unsigned copy = 0; copy < copies && ids.size() < slots; ++copy)
            ids.push_back(group);
    }
    std::shuffle(ids.begin(), ids.end(), rng);
    if (pattern == 2) {
        ids[0] = -1;
        ids[2] = ids[3];
        ids.back() = -2;
    }
    return ids;
}

double measure(const Operator& op, bool reuse, const block_q2_K* weights, hipStream_t stream) {
    hipGraph_t graph;
    hipGraphExec_t executable;
    check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    op.run(reuse, weights, stream);
    check(hipStreamEndCapture(stream, &graph));
    check(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    check(hipGraphLaunch(executable, stream));
    check(hipStreamSynchronize(stream));
    constexpr int repetitions = 6;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repetitions; ++i)
        check(hipGraphLaunch(executable, stream));
    check(hipStreamSynchronize(stream));
    const auto elapsed = std::chrono::steady_clock::now() - start;
    check(hipGraphExecDestroy(executable));
    check(hipGraphDestroy(graph));
    return std::chrono::duration<double, std::micro>(elapsed).count() / repetitions;
}

bool run_case(unsigned width, unsigned pattern, const block_q2_K* weights,
              bool timed, hipStream_t stream) {
    Operator op{width};
    std::mt19937 rng(17011 + width * 19 + pattern);
    const auto route = routes(width, pattern, rng);
    op.ids.upload(route);
    std::vector<float> raw(op.raw.size);
    for (size_t i = 0; i < raw.size(); ++i)
        raw[i] = i / 32 % 19 ? (static_cast<int>(rng() % 4095) - 2047) * (1.0f / 1024) : 0.0f;
    op.raw.upload(raw);
    check(hipMemsetAsync(op.control.data, 0xA5, op.control.size * sizeof(float), stream));
    check(hipMemsetAsync(op.candidate.data, 0x5A, op.candidate.size * sizeof(float), stream));
    op.run(false, weights, stream);
    check(hipStreamSynchronize(stream));
    const auto control_packed = op.packed.download(op.packed.size);
    op.run(true, weights, stream);
    check(hipStreamSynchronize(stream));
    if(op.ids.download(op.slots)!=route) return false;
    const auto candidate_packed = op.packed.download(op.packed.size);
    const size_t packed_bytes = control_packed.size() * sizeof(control_packed.front());
    if (std::memcmp(control_packed.data(), candidate_packed.data(), packed_bytes) != 0) {
        std::fprintf(stderr, "Q8_1 mismatch width=%u pattern=%u\n", width, pattern);
        return false;
    }
    for (size_t slot = 0; slot < op.slots; ++slot) {
        const auto* const tail = reinterpret_cast<const unsigned char*>(
            &control_packed[slot * Q8Stride + Input / 32]);
        for (unsigned byte = 0; byte < (Q8Stride - Input / 32) * sizeof(block_q8_1); ++byte) {
            if (tail[byte] != 0) {
                std::fprintf(stderr, "Q8_1 padding is not canonical zero at slot=%zu byte=%u\n", slot, byte);
                return false;
            }
        }
    }
    std::printf("packing %u %u %zu\n", width, pattern, packed_bytes);
    const auto control = op.control.download(op.control.size), candidate = op.candidate.download(op.candidate.size);
    for (size_t i = 0; i < control.size(); ++i) {
        const auto a = std::bit_cast<uint32_t>(control[i]);
        const auto b = std::bit_cast<uint32_t>(candidate[i]);
        if (i < Guard || i >= control.size() - Guard) {
            if (a != 0xa5a5a5a5 || b != 0x5a5a5a5a) return false;
        } else if (a != b) {
            std::fprintf(stderr, "mismatch width=%u pattern=%u index=%zu control=%08x candidate=%08x\n",
                         width, pattern, i - Guard, a, b);
            return false;
        }
    }
    std::printf("exact %u %u %zu\n", width, pattern, op.slots * Output);
    if (timed) {
        for (unsigned trial = 0; trial < 6; ++trial) {
            const bool reuse = trial % 2;
            const double a = measure(op, reuse, weights, stream);
            const double b = measure(op, !reuse, weights, stream);
            std::printf("timing %u %u %u %.6f %.6f\n", width, pattern, trial, reuse ? b : a, reuse ? a : b);
        }
    }
    return true;
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--build-info") == 0) {
        std::puts(R"({"suite":"g01-q2-down-dot","arch":"gfx1151","synthetic":true})");
        return 0;
    }
    if (argc != 2 || (std::strcmp(argv[1], "--check") && std::strcmp(argv[1], "--time")))
        return 2;
    const bool timed = std::strcmp(argv[1], "--time") == 0;
    std::vector<block_q2_K> host(size_t(Experts) * Output * 3);
    std::mt19937 rng(15377);
    for (auto& block : host) {
        for (auto& code : block.qs) code = rng();
        for (auto& scale : block.scales) scale = rng();
        const uint16_t scale[2] = {static_cast<uint16_t>(0x2400 + rng() % 1024),
                                   static_cast<uint16_t>(0x2600 + rng() % 1024)};
        std::memcpy(&block.dm, scale, sizeof(scale));
    }
    // Keep an active real partial and place exceptional scale pairs at
    // different output rows in the physical block containing the zero tail.
    constexpr uint16_t exceptional[][2] = {{0x7c00, 0x3c00}, {0x3c00, 0xfc00},
                                           {0x7e02, 0x8000}, {0x8000, 0x0000}};
    for (unsigned expert = 0; expert < Experts; ++expert) {
        for (unsigned row = 0; row < 4; ++row) {
            auto& tail = host[(expert * Output + row) * 3 + 2];
            std::memcpy(&tail.dm, exceptional[row], sizeof(tail.dm));
        }
    }
    hipDeviceProp_t prop{};check(hipGetDeviceProperties(&prop,0));
    if(std::strncmp(prop.gcnArchName,"gfx1151",7) || prop.warpSize!=32) return 7;
    Buffer<block_q2_K> device(host.size());
    device.upload(host);
    hipStream_t stream;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    // The factored sum failed bit parity. Retain it only for reproducing
    // the negative control. The scale-load comparison is independent.
#ifdef LIE_Q2_DOWN_REPLAY_REJECTED
    constexpr unsigned arms = 4;
#else
    constexpr unsigned arms = 2;
#endif
    for (unsigned run = 1; run <= arms; ++run) {
        strategy=run+1;
        std::printf("variant %u\n",strategy);
        for (unsigned width : {1u, 8u, 9u, 12u, 16u, 24u})
        for (unsigned pattern = 0; pattern < (width==16?51:3); ++pattern)
            if (!run_case(width, pattern, device.data, timed, stream))
                return 1;
    }
    const auto after=device.download(host.size());
    if(std::memcmp(host.data(),after.data(),host.size()*sizeof(block_q2_K)))return 6;
    check(hipStreamDestroy(stream));
    return 0;
}
