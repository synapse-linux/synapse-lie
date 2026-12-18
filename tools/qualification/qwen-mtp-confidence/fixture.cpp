// SPDX-License-Identifier: MIT
// Fixed-logit HIP qualification. No model is loaded.
#include "confidence.h"
#include "lie/qwen_mtp_vocab.h"
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

static void check(hipError_t rc) {
    if (rc != hipSuccess) throw std::runtime_error(hipGetErrorString(rc));
}

template<class T> struct Device {
    T *p = nullptr;
    explicit Device(size_t n) { check(hipMalloc(reinterpret_cast<void **>(&p), n*sizeof(T))); }
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
    ~Device() { if (p) (void)hipFree(p); }
    void close() { check(hipFree(p)); p = nullptr; }
};

int main() try {
    constexpr uint32_t full = 248320;
    constexpr uint32_t prefix = LIE_QWEN_MTP_DRAFT_PREFIX;
    constexpr uint32_t slots = LIE_QWEN_MTP_DRAFT_TABLE;
    Device<float> logits(full);
    Device<int32_t> winner(1), table(slots);
    Device<uint32_t> output(4);
    std::vector<int32_t> ids(slots);
    for (uint32_t i = 0; i < slots; ++i) ids[i] = full - 1 - i;
    check(hipMemcpy(table.p, ids.data(), ids.size()*sizeof(int32_t), hipMemcpyHostToDevice));
    if (lie_g01_draft_confidence(logits.p, winner.p, prefix+slots, nullptr, output.p, nullptr) ||
        lie_g01_draft_confidence(logits.p, winner.p, full, table.p, output.p, nullptr) ||
        lie_g01_draft_confidence(nullptr, winner.p, full, nullptr, output.p, nullptr))
        throw std::runtime_error("invalid layout accepted");
    int tests = 0;
    double worst = 0;
    for (uint32_t n : {prefix + slots, full}) {
        const auto map = n == full ? nullptr : table.p;
        for (int kind = 0; kind < 9; ++kind) {
            std::vector<float> x(n, -INFINITY);
            int32_t id = static_cast<int32_t>(n - 1);
            if (kind == 0) {
                std::fill(x.begin(), x.end(), 0.0F);
                id = 0;
            } else if (kind == 1) {
                for (uint32_t i = 0; i < n; ++i)
                    x[i] = -0.02F*float(i % 991);
                x[id] = 4;
            } else if (kind <= 3) {
                const double probability = kind == 2 ? 0.5999 : 0.6001;
                x[id] = 0;
                x[0] = static_cast<float>(std::log((1-probability)/probability));
                x[1] = NAN;
            } else if (kind == 4) {
                id = prefix;
                x[id] = 50;
            } else if (kind == 5) {
                id = prefix - 1;
                x[id] = 33;
                x[prefix] = 33;
            } else if (kind == 6) {
                x[id] = NAN;
            } else if (kind == 7) {
                id = -1;
            } else {
                id = static_cast<int32_t>(n);
            }
            check(hipMemcpy(logits.p, x.data(), n*sizeof(float), hipMemcpyHostToDevice));
            check(hipMemcpy(winner.p, &id, sizeof(id), hipMemcpyHostToDevice));
            if (!lie_g01_draft_confidence(logits.p, winner.p, n, map, output.p, nullptr))
                throw std::runtime_error("confidence dispatch failed");
            std::array<uint32_t, 4> r{};
            check(hipMemcpy(r.data(), output.p, sizeof(r), hipMemcpyDeviceToHost));
            const uint32_t local = static_cast<uint32_t>(id);
            const uint32_t physical = local >= n ? UINT32_MAX :
                (map && local >= prefix ? static_cast<uint32_t>(ids[local-prefix]) : local);
            double sum = 0;
            if (local < n && std::isfinite(x[local]))
                for (float v : x)
                    if (std::isfinite(v)) sum += std::exp(double(v)-x[local]);
            const double expected = sum > 0 ? 1/sum : 0;
            const double p = std::bit_cast<float>(r[1]);
            worst = std::max(worst, std::abs(p-expected));
            if (r[0] != (local < n ? local : 0) || r[2] != local || r[3] != physical ||
                !std::isfinite(p) || p < 0 || p > 1 || (expected == 0 && p != 0) ||
                std::abs(p-expected) > 2e-6 * expected || (p < 0.60F) != (expected < 0.60F))
                throw std::runtime_error("wrong probability, remap or threshold decision");
            ++tests;
        }
    }
    output.close();
    table.close();
    winner.close();
    logits.close();
    std::printf("{\"fixed_logits\":%d,\"refused\":3,\"max_abs_error\":%.9g}\n", tests, worst);
    return 0;
} catch (const std::exception &error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
