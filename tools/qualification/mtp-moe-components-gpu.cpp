// SPDX-License-Identifier: MIT
// Fixed operands for existing MTP target MoE leaves. No model or speed claim.
#include "lie/hip_qwen_moe_vector.h"
#include "lie/hip_qwen_vector.h"
#include "kernels/hip/quantized_formats.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace lie::hip_formats;
static void check(hipError_t s) {
    if (s != hipSuccess) throw std::runtime_error(hipGetErrorString(s));
}
struct Buffers {
    std::vector<void *> pointers;
    template<class T> T *take(std::size_t n) {
        void *p = nullptr;
        check(hipMalloc(&p, n * sizeof(T)));
        pointers.push_back(p);
        return static_cast<T *>(p);
    }
    bool close() {
        bool ok = hipDeviceSynchronize() == hipSuccess;
        for (auto *p : pointers) if (hipFree(p) != hipSuccess) ok = false;
        pointers.clear();
        return ok;
    }
};
static std::uint32_t next(std::uint32_t &s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s;
}
template<class T> static void upload(T *d, const std::vector<T> &h) {
    check(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
}
template<class T> static std::vector<T> read(const T *d, std::size_t n) {
    std::vector<T> h(n);
    check(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
    return h;
}
struct Difference {
    std::size_t bits = 0, nonfinite = 0, first = SIZE_MAX;
    double max_absolute = 0;
};
static Difference difference(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) throw std::runtime_error("Comparison extent differs");
    Difference d;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) ++d.nonfinite;
        if (std::bit_cast<std::uint32_t>(a[i]) != std::bit_cast<std::uint32_t>(b[i])) {
            ++d.bits;
            if (d.first == SIZE_MAX) d.first = i;
        }
        d.max_absolute = std::max(d.max_absolute, std::abs(double(a[i]) - double(b[i])));
    }
    return d;
}
int main(int argc, char **argv) {
    if (argc == 2 && std::strcmp(argv[1], "--build-info") == 0) {
        std::puts("{\"target\":\"" LIE_HIP_ARCHITECTURE "\",\"synthetic\":true,\"model_inference\":false,\"performance_assessed\":false}");
        return 0;
    }
    const bool exact_down = argc == 2 && std::strcmp(argv[1], "--exact-down") == 0;
    if (argc != 1 && !exact_down) return 2;
    Buffers owned;
    unsigned cases = 0, failed = 0;
    std::uint64_t compared = 0;
    bool complete = false, detector = false;
    try {
        owned.pointers.reserve(16);
        hipDeviceProp_t properties{};
        check(hipGetDeviceProperties(&properties, 0));
        if (std::strncmp(properties.gcnArchName, LIE_HIP_ARCHITECTURE,
                         std::strlen(LIE_HIP_ARCHITECTURE)) != 0 || properties.warpSize != 32)
            throw std::runtime_error("Fixture requires its compiled wave32 target");
        constexpr std::uint32_t hidden = 2560, ff = 640, used = 10, experts = 16, max_rows = 8;
        std::uint32_t rng = 0x75627a9u;
        std::vector<block_iq2_xxs> gate(experts * ff * hidden / 256), up(gate.size());
        for (auto *weights : {&gate, &up}) for (auto &b : *weights) {
            b.d = __float2half(float(1 + next(rng) % 7) / 4096.0F);
            for (auto &q : b.qs) q = static_cast<std::uint16_t>(next(rng));
        }
        std::vector<block_q2_K> down(experts * hidden * 768 / 256);
        for (auto &b : down) {
            b.data.d = __float2half(float(1 + next(rng) % 7) / 1024.0F);
            b.data.dmin = __float2half(float(1 + next(rng) % 7) / 1024.0F);
            for (auto &q : b.qs) q = static_cast<std::uint8_t>(next(rng));
            for (auto &s : b.scales) s = static_cast<std::uint8_t>(next(rng));
        }
        std::vector<block_q8_0> shared_gate(ff * hidden / 32), shared_up(shared_gate.size());
        for (auto *weights : {&shared_gate, &shared_up}) for (auto &b : *weights) {
            b.d = __float2half(float(1 + next(rng) % 7) / 1024.0F);
            for (auto &q : b.qs) q = static_cast<std::int8_t>(int(next(rng) % 31) - 15);
        }
        auto *dg = owned.take<block_iq2_xxs>(gate.size());
        auto *du = owned.take<block_iq2_xxs>(up.size());
        auto *dd = owned.take<block_q2_K>(down.size());
        auto *dsg = owned.take<block_q8_0>(shared_gate.size());
        auto *dsu = owned.take<block_q8_0>(shared_up.size());
        upload(dg, gate); upload(du, up); upload(dd, down);
        upload(dsg, shared_gate); upload(dsu, shared_up);
        auto *dx = owned.take<float>(max_rows * used * hidden);
        lie_qwen_q8_1_plan capacity{};
        if (!lie_qwen_q8_1_contiguous(max_rows * used, hidden, &capacity))
            throw std::runtime_error("Quantized capacity refused");
        auto *dq = owned.take<std::uint8_t>(capacity.bytes);
        auto *dqr = owned.take<std::uint8_t>(capacity.bytes);
        auto *ids = owned.take<std::int32_t>(max_rows * used);
        auto *groups = owned.take<std::int32_t>(max_rows * used * (max_rows + 1));
        constexpr std::size_t guard = 16;
        const std::size_t out_capacity = max_rows * used * hidden + 2 * guard;
        auto *batched = owned.take<float>(out_capacity);
        auto *serial = owned.take<float>(out_capacity);
        const auto emit = [&](const char *op, unsigned rows, unsigned pattern,
                              const std::vector<float> &a, const std::vector<float> &b) {
            const auto d = difference(a, b);
            const std::size_t active = rows * (std::strcmp(op, "shared-q8-gate-up") == 0 ? ff :
                used * (std::strncmp(op, "q2-down", 7) == 0 ? hidden : ff));
            bool guards = true;
            for (const auto *v : {&a, &b}) for (std::size_t i = 0; i < v->size(); ++i)
                if ((i < guard || i >= guard + active) && (*v)[i] != -12345.25F) guards = false;
            ++cases; compared += a.size();
            if (d.bits || d.nonfinite || !guards) ++failed;
            std::printf("{\"operation\":\"%s\",\"rows\":%u,\"pattern\":%u,\"elements\":%zu,\"different_bits\":%zu,\"nonfinite\":%zu,\"first_difference\":%lld,\"max_absolute\":%.17g,\"guards_intact\":%s}\n",
                op, rows, pattern, a.size(), d.bits, d.nonfinite,
                d.first == SIZE_MAX ? -1LL : static_cast<long long>(d.first), d.max_absolute, guards ? "true" : "false");
            std::fflush(stdout);
        };
        const auto outputs = [&] {
            check(hipDeviceSynchronize());
            return std::pair(read(batched, out_capacity), read(serial, out_capacity));
        };
        const auto reset = [&] {
            std::vector<float> sentinel(out_capacity, -12345.25F);
            upload(batched, sentinel); upload(serial, sentinel);
        };
        // The checker must reject a finite changed output, rather than pass
        // by tolerance, empty extent, or a shared zero initialization.
        detector = difference({1.0F, -2.0F}, {1.0F, -2.00001F}).bits == 1;
        for (std::uint32_t rows : {1u, 2u, 3u, 4u, 7u, 8u}) {
            for (unsigned pattern = 0; pattern < 4; ++pattern) {
                std::vector<float> x(rows * hidden);
                for (auto &v : x) {
                    v = float(int(next(rng) % 20001) - 10000) / 8192.0F;
                    if (pattern == 2) v *= 16.0F;
                    if (pattern == 3) v = 0;
                }
                std::vector<std::int32_t> routes(rows * used);
                for (unsigned r = 0; r < rows; ++r) for (unsigned u = 0; u < used; ++u)
                    routes[r * used + u] = pattern == 1 && (r + u) % 3 == 0 ? -1 :
                        static_cast<std::int32_t>(((pattern == 2 && u >= 8 ? u - 8 : u) +
                            (pattern == 0 ? 0 : r * 7)) % experts);
                upload(dx, x); upload(ids, routes);
                lie_qwen_q8_1_plan q{};
                if (!lie_qwen_q8_1_contiguous(rows, hidden, &q))
                    throw std::runtime_error("Input quantization plan refused");
                check(hipMemset(dq, 0x53, q.bytes)); check(hipMemset(dqr, 0x53, q.bytes));
                if (lie_hip_qwen_quantize_q8_1(dx, dq, rows, hidden, nullptr))
                    throw std::runtime_error("Batch quantization refused");
                const auto stride = q.bytes / rows;
                for (unsigned r = 0; r < rows; ++r)
                    if (lie_hip_qwen_quantize_q8_1(dx + r * hidden, dqr + r * stride, 1, hidden, nullptr))
                        throw std::runtime_error("Serial quantization refused");
                check(hipDeviceSynchronize());
                const auto qb = read(dq, q.bytes), qs = read(dqr, q.bytes);
                ++cases; compared += q.bytes;
                const auto different = std::inner_product(qb.begin(), qb.end(), qs.begin(), std::size_t{0},
                    std::plus<>(), [](auto a, auto b) { return a != b ? 1u : 0u; });
                if (different) ++failed;
                std::printf("{\"operation\":\"quantize-q8-1\",\"rows\":%u,\"pattern\":%u,\"bytes\":%zu,\"different_bytes\":%zu}\n", rows, pattern, q.bytes, different);
                reset();
                lie_qwen_moe_vector_shape shape{16, hidden, ff, rows, used,
                    static_cast<std::uint32_t>(q.view.padded_columns / 32), true, false};
                if (!lie_hip_qwen_moe_vector(&shape, dg, du, dq, ids, groups, batched + guard, nullptr))
                    throw std::runtime_error("Grouped IQ2 gate/up refused");
                shape.tokens = 1;
                for (unsigned r = 0; r < rows; ++r)
                    if (!lie_hip_qwen_moe_vector(&shape, dg, du, dqr + r * stride,
                        ids + r * used, nullptr, serial + guard + r * used * ff, nullptr))
                        throw std::runtime_error("Serial IQ2 gate/up refused");
                auto [bg, sg] = outputs(); emit("iq2-gate-up", rows, pattern, bg, sg);
                reset();
                if (lie_hip_qwen_q8_vector(dsu, dsg, dq, batched + guard, ff, rows, hidden, nullptr))
                    throw std::runtime_error("Batch shared Q8 gate/up refused");
                for (unsigned r = 0; r < rows; ++r)
                    if (lie_hip_qwen_q8_vector(dsu, dsg, dqr + r * stride,
                        serial + guard + r * ff, ff, 1, hidden, nullptr))
                        throw std::runtime_error("Serial shared Q8 gate/up refused");
                auto [bs, ss] = outputs(); emit("shared-q8-gate-up", rows, pattern, bs, ss);
                // Reuse exactly the serial gate/up results as both down inputs;
                // this isolates down arithmetic from any gate/up difference.
                std::vector<float> middle(rows * used * ff);
                std::copy_n(sg.begin() + guard, middle.size(), middle.begin());
                upload(dx, middle);
                if (!lie_qwen_q8_1_contiguous(rows * used, ff, &q))
                    throw std::runtime_error("Down quantization plan refused");
                if (lie_hip_qwen_quantize_q8_1(dx, dq, rows * used, ff, nullptr))
                    throw std::runtime_error("Down quantization refused");
                if (exact_down) {
                    // The selected down wrapper uses planes for flattened
                    // slots. Compare its exact enqueue view against ten-slot
                    // views for each target row, including padded bytes.
                    const lie_qwen_q8_1_view all{ff, q.view.padded_columns,
                        ff, ff, ff * rows * used, 1, rows * used, 1};
                    if (!lie_hip_qwen_quantize_q8_1_enqueue(dx, dq, &all, nullptr))
                        throw std::runtime_error("Exact batch down quantization refused");
                    const lie_qwen_q8_1_view one{ff, q.view.padded_columns,
                        ff, ff, ff * used, 1, used, 1};
                    for (unsigned r = 0; r < rows; ++r)
                        if (!lie_hip_qwen_quantize_q8_1_enqueue(dx + r * used * ff,
                            dqr + r * q.bytes / rows, &one, nullptr))
                            throw std::runtime_error("Exact serial down quantization refused");
                    check(hipDeviceSynchronize());
                    const auto batch_bytes = read(dq, q.bytes), serial_bytes = read(dqr, q.bytes);
                    const auto changed = std::inner_product(batch_bytes.begin(), batch_bytes.end(),
                        serial_bytes.begin(), std::size_t{0}, std::plus<>(),
                        [](auto a, auto b) { return a != b ? 1u : 0u; });
                    ++cases; compared += q.bytes;
                    if (changed) ++failed;
                    std::printf("{\"operation\":\"down-quantize-q8-1\",\"rows\":%u,\"pattern\":%u,\"bytes\":%zu,\"different_bytes\":%zu}\n",
                        rows, pattern, q.bytes, changed);
                }
                reset();
                shape = {10, 768, hidden, rows * used, 1,
                    static_cast<std::uint32_t>(q.view.padded_columns / 32), false, exact_down};
                if (!lie_hip_qwen_moe_vector(&shape, dd, nullptr, dq, ids, nullptr, batched + guard, nullptr))
                    throw std::runtime_error("Batched Q2 down refused");
                shape.tokens = used; shape.fixed_q2_down = true;
                const auto down_stride = q.bytes / (rows * used);
                for (unsigned r = 0; r < rows; ++r)
                    if (!lie_hip_qwen_moe_vector(&shape, dd, nullptr, dq + r * used * down_stride,
                        ids + r * used, nullptr, serial + guard + r * used * hidden, nullptr))
                        throw std::runtime_error("Serial fixed Q2 down refused");
                auto [bd, sd] = outputs(); emit(exact_down ? "q2-down-exact" : "q2-down", rows, pattern, bd, sd);
            }
        }
        complete = cases == (exact_down ? 120 : 96) && detector;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "MTP component fixture: %s\n", e.what());
    }
    const bool retired = owned.close();
    std::printf("{\"synthetic\":true,\"model_inference\":false,\"performance_assessed\":false,\"cases\":%u,\"failed_cases\":%u,\"compared\":%llu,\"detector_verified\":%s,\"complete\":%s,\"retired\":%s}\n",
        cases, failed, static_cast<unsigned long long>(compared), detector ? "true" : "false",
        complete ? "true" : "false", retired ? "true" : "false");
    return complete && !failed && retired ? 0 : 1;
}
