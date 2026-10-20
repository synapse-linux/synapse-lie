// SPDX-License-Identifier: MIT
// Fixed-operand device qualification; no model inference or throughput result.
#include "lie/hip_qwen_token_ops.h"
#include "lie/hip_gpu_selection.h"
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

static void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
static void require(bool value, const char *what) {
    if (!value) throw std::runtime_error(what);
}
struct Storage {
    std::vector<void *> buffers;
    template<class T> T *take(std::size_t n) {
        void *p = nullptr; check(hipMalloc(&p, n * sizeof(T)));
        buffers.push_back(p); return static_cast<T *>(p);
    }
    bool close() {
        bool ok = hipDeviceSynchronize() == hipSuccess;
        for (auto *p : buffers) if (hipFree(p) != hipSuccess) ok = false;
        buffers.clear(); return ok;
    }
};
template<class T> static void upload(T *device, const std::vector<T>& v) {
    check(hipMemcpy(device, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
}
template<class T> static std::vector<T> download(const T *device, std::size_t n) {
    std::vector<T> v(n); check(hipMemcpy(v.data(), device, n * sizeof(T), hipMemcpyDeviceToHost));
    return v;
}
static uint64_t different(const std::vector<float>& a, const std::vector<float>& b) {
    require(a.size() == b.size(), "oracle span mismatch");
    uint64_t n = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
        n += std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i]);
    return n;
}
static unsigned cases = 0, failed = 0, fp64_discriminators = 0;
static uint64_t compared = 0;
static void report(const char *op, uint32_t rows, uint32_t width, int pattern,
                   uint64_t bits, bool guards, bool inputs) {
    ++cases; failed += bits != 0 || !guards || !inputs;
    std::printf("{\"operation\":\"%s\",\"rows\":%u,\"width\":%u,\"pattern\":%d,"
                "\"different_bits\":%llu,\"guards_intact\":%s,\"inputs_unchanged\":%s}\n",
                op, rows, width, pattern, static_cast<unsigned long long>(bits),
                guards ? "true" : "false", inputs ? "true" : "false");
}
static lie_gpu_argmax_candidate winner(const std::vector<float>& logits, uint32_t row,
    uint32_t vocab, const std::vector<lie_sampling_penalty>& records,
    const lie_gpu_greedy_penalty_rows& batch, float repeat, float frequency,
    float presence, bool narrow = false) {
    double best = -std::numeric_limits<double>::infinity();
    int32_t id = -1;
    for (uint32_t t = 0; t < vocab; ++t) {
        const float raw = logits[std::size_t(row) * vocab + t];
        if (!std::isfinite(raw)) continue;
        double value = raw;
        // Independent linear history oracle, not the device binary search/reduction.
        for (uint32_t p = batch.offsets[row]; p < batch.offsets[row + 1]; ++p) {
            const auto& history = records[p];
            if (history.token != t) continue;
            if (history.repeated && repeat != 1.0f)
                value = value <= 0 ? value * double(repeat) : value / double(repeat);
            value += -(double(frequency) * double(history.generated_count));
            if (history.generated_count) value += -double(presence);
            break;
        }
        if (narrow) value = float(value);
        if (id < 0 || value > best) { best = value; id = int32_t(t); }
    }
    return id < 0 ? lie_gpu_argmax_candidate{NAN, -1}
                  : lie_gpu_argmax_candidate{logits[std::size_t(row) * vocab + uint32_t(id)], id};
}
int main(int argc, char **argv) {
    if (argc == 2 && std::strcmp(argv[1], "--build-info") == 0) {
        std::puts("{\"target\":\"" LIE_HIP_ARCHITECTURE "\",\"synthetic\":true,\"model_inference\":false,\"oracle\":\"fixed-operands-and-fp64\"}");
        return 0;
    }
    if (argc != 1) return 2;
    Storage owned; bool complete = false, detector = false;
    try {
        owned.buffers.reserve(8);
        hipDeviceProp_t props{}; check(hipGetDeviceProperties(&props, 0));
        require(std::strncmp(props.gcnArchName, LIE_HIP_ARCHITECTURE,
                              std::strlen(LIE_HIP_ARCHITECTURE)) == 0 && props.warpSize == 32,
                "fixture requires its exact wave32 GPU target");
        constexpr std::size_t capacity = 120000;
        auto *base = owned.take<float>(capacity), *alt = owned.take<float>(capacity);
        auto *out = owned.take<float>(capacity); auto *row_device = owned.take<int32_t>(1);
        constexpr std::size_t guard = 8;
        for (uint32_t rows : {1u, 2u, 3u, 8u})
            for (uint32_t width : {1u, 4u, 28u, 1024u, 1028u, 2560u, 10240u})
                for (int alignment = 0; alignment < 4; ++alignment)
                    for (int32_t row : {-1, 2}) {
                        const std::size_t a = guard + (alignment == 1);
                        const std::size_t b = guard + (alignment == 2);
                        const std::size_t c = guard + (alignment == 3);
                        const std::size_t n = std::size_t(rows) * width;
                        std::vector<float> x((rows + 2) * std::size_t(width) + 20), y(n + 20);
                        std::vector<float> expected(n + 20, -83.125f);
                        for (std::size_t i = 0; i < x.size(); ++i)
                            x[i] = std::bit_cast<float>(uint32_t(i * 977u + 0x7f800001u));
                        for (std::size_t i = 0; i < y.size(); ++i)
                            y[i] = std::bit_cast<float>(uint32_t(i * 37u + 0x80000000u));
                        std::copy_n(row < 0 ? y.data() + b : x.data() + a + row * width,
                                    n, expected.data() + c);
                        upload(base, x); upload(alt, y); upload(out, std::vector<float>(n + 20, -83.125f));
                        check(hipMemcpy(row_device, &row, sizeof(row), hipMemcpyHostToDevice));
                        require(lie_hip_qwen_mtp_hidden(base + a, alt + b, row_device, out + c,
                                                       rows, width, nullptr), "hidden binding refused");
                        check(hipDeviceSynchronize());
                        const auto actual = download(out, expected.size());
                        const uint64_t diff = different(actual, expected);
                        const bool unchanged = !different(download(base, x.size()), x) &&
                                               !different(download(alt, y.size()), y);
                        compared += expected.size();
                        report("mtp-hidden", rows, width, alignment * 2 + (row >= 0), diff,
                               !different(std::vector<float>(actual.begin(), actual.begin() + c),
                                          std::vector<float>(expected.begin(), expected.begin() + c)) &&
                               !different(std::vector<float>(actual.begin() + c + n, actual.end()),
                                          std::vector<float>(expected.begin() + c + n, expected.end())), unchanged);
                        if (!detector) { auto wrong = expected; wrong[c] = std::bit_cast<float>(std::bit_cast<uint32_t>(wrong[c]) ^ 1u);
                                         detector = different(actual, wrong) != 0; }
                    }
        for (uint32_t rows : {1u, 3u, 8u})
            for (uint32_t hidden : {1u, 4u, 28u, 1024u, 1028u, 2560u})
                for (uint32_t streams : {1u, 4u})
                    for (int alignment = 0; alignment < 3; ++alignment) {
                        const std::size_t a = guard + (alignment == 1), c = guard + (alignment == 2);
                        const std::size_t n = std::size_t(rows) * hidden * streams;
                        std::vector<float> x(std::size_t(rows) * hidden + 20), y(n + 20, -83.125f);
                        for (std::size_t i = 0; i < x.size(); ++i) x[i] = float(int(i * 13 % 4093) - 2046) * 0.125f;
                        for (std::size_t i = 0; i < n; ++i) y[c + i] = float(int(i * 7 % 101) - 50) * 0.25f;
                        auto expected = y;
                        for (uint32_t r = 0; r < rows; ++r)
                            for (uint32_t i = 0; i < streams * hidden; ++i)
                                expected[c + std::size_t(r) * streams * hidden + i] += x[a + std::size_t(r) * hidden + i % hidden];
                        upload(base, x); upload(out, y);
                        require(lie_hip_qwen_mtp_embed(base + a, out + c, rows, hidden, streams, nullptr), "embedding binding refused");
                        check(hipDeviceSynchronize()); const auto actual = download(out, expected.size());
                        const auto diff = different(actual, expected); compared += expected.size();
                        bool guards = true;
                        for (std::size_t i = 0; i < actual.size(); ++i)
                            if ((i < c || i >= c + n) && std::bit_cast<uint32_t>(actual[i]) != std::bit_cast<uint32_t>(y[i])) guards = false;
                        report("mtp-embedding", rows, hidden, int(streams) * 3 + alignment, diff, guards,
                               !different(download(base, x.size()), x));
                    }
        auto *logits_device = owned.take<float>(7 * 248320);
        auto *penalties_device = owned.take<lie_sampling_penalty>(64);
        auto *scratch = owned.take<lie_gpu_penalty_argmax_candidate>(7 * LIE_GPU_ARGMAX_PARTS + 2);
        auto *chosen = owned.take<lie_gpu_argmax_candidate>(9);
        for (uint32_t rows : {1u, 2u, 3u, 7u})
            for (uint32_t vocab : {1u, 7u, 257u, 1025u, 248320u})
                for (int pattern = 0; pattern < 7; ++pattern) {
                    std::vector<float> logits(std::size_t(rows) * vocab);
                    std::vector<lie_sampling_penalty> penalties;
                    lie_gpu_greedy_penalty_rows batch{}; batch.penalties = penalties_device;
                    float repeat = pattern == 1 || pattern == 2 ? 1.1f : 1.0f;
                    float frequency = pattern == 6 ? 1e-9f : pattern == 3 ? 0.25f : 0;
                    float presence = pattern == 3 ? -0.5f : 0;
                    for (uint32_t r = 0; r < rows; ++r) {
                        for (uint32_t t = 0; t < vocab; ++t) {
                            float v = float(int((std::size_t(r) * 11 + t * 19) % 1009) - 504) * 0.125f;
                            if (pattern == 2) v = -std::fabs(v) - 1;
                            if (pattern == 4) v = t % 2 ? INFINITY : NAN;
                            if (pattern == 5) v = t % 2 ? -0.0f : 0.0f;
                            if (pattern == 6) v = t < 2 ? 1.0f : -2.0f;
                            logits[std::size_t(r) * vocab + t] = v;
                        }
                        if (pattern != 0) {
                            std::vector<uint32_t> ids = pattern == 6 ? std::vector<uint32_t>{0}
                                : std::vector<uint32_t>{0, vocab / 2, vocab - 1};
                            std::sort(ids.begin(), ids.end()); ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
                            for (auto id : ids) penalties.push_back({id, pattern == 6 ? 1u : 1u + (id + r) % 17, 1});
                        }
                        batch.offsets[r + 1] = uint32_t(penalties.size());
                    }
                    const lie_gpu_argmax_candidate sentinel{-83.125f, -231};
                    const lie_gpu_penalty_argmax_candidate wide_sentinel{-83.125, -231};
                    std::vector<lie_gpu_argmax_candidate> expected(rows + 2, sentinel);
                    for (uint32_t r = 0; r < rows; ++r) {
                        expected[r + 1] = winner(logits, r, vocab, penalties, batch, repeat, frequency, presence);
                        if (pattern == 6 && vocab > 1)
                            fp64_discriminators += winner(logits, r, vocab, penalties, batch, repeat, frequency, presence, true).index != expected[r + 1].index;
                    }
                    upload(logits_device, logits);
                    if (!penalties.empty()) upload(penalties_device, penalties);
                    upload(chosen, std::vector<lie_gpu_argmax_candidate>(rows + 2, sentinel));
                    upload(scratch, std::vector<lie_gpu_penalty_argmax_candidate>(rows * LIE_GPU_ARGMAX_PARTS + 2, wide_sentinel));
                    require(lie_hip_penalized_argmax(logits_device, batch, repeat, frequency, presence,
                        scratch + 1, chosen + 1, rows, vocab, nullptr), "penalty binding refused");
                    check(hipDeviceSynchronize()); const auto actual = download(chosen, expected.size());
                    uint64_t diff = 0;
                    for (std::size_t i = 0; i < actual.size(); ++i)
                        diff += actual[i].index != expected[i].index ||
                            (std::isnan(expected[i].value) ? !std::isnan(actual[i].value)
                             : std::bit_cast<uint32_t>(actual[i].value) != std::bit_cast<uint32_t>(expected[i].value));
                    const auto partials = download(scratch, rows * LIE_GPU_ARGMAX_PARTS + 2);
                    bool guards = partials.front().value == wide_sentinel.value && partials.front().index == wide_sentinel.index &&
                                  partials.back().value == wide_sentinel.value && partials.back().index == wide_sentinel.index;
                    guards = guards && actual.front().index == sentinel.index && actual.back().index == sentinel.index;
                    auto copied_penalties = download(penalties_device, penalties.size());
                    const bool inputs = !different(download(logits_device, logits.size()), logits) &&
                        (penalties.empty() || std::memcmp(copied_penalties.data(), penalties.data(), penalties.size() * sizeof(penalties[0])) == 0);
                    compared += expected.size();
                    report("mtp-penalized-argmax", rows, vocab, pattern, diff, guards, inputs);
                }
        complete = true;
    } catch (const std::exception& e) { std::fprintf(stderr, "Synthetic MTP kernel fixture: %s\n", e.what()); }
    const bool retired = owned.close();
    std::printf("{\"synthetic\":true,\"model_inference\":false,\"performance_assessed\":false,"
                "\"complete\":%s,\"cases\":%u,\"failed_cases\":%u,\"compared_elements\":%llu,"
                "\"detector_verified\":%s,\"fp64_discriminators\":%u,\"retired\":%s}\n",
                complete ? "true" : "false", cases, failed, static_cast<unsigned long long>(compared),
                detector ? "true" : "false", fp64_discriminators, retired ? "true" : "false");
    return complete && cases == 472 && failed == 0 && detector && fp64_discriminators == 52 && retired ? 0 : 1;
}
