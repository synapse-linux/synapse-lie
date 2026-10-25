// SPDX-License-Identifier: MIT
// Original Q2 native48 versus existing native48/native16. Synthetic operands,
// historical real counts/maps. No new numerical kernel or model admission.
#include "q2-probe-common.hpp"
#include "q2-native-tail16-binding.h"
#include "lie/qwen_route_tail16.h"
#include "iq2-real-route-fixture.h"
#include "iq2-real-route-data.h"
#include "q2-native-tail16-symbols.h"
#include <openssl/sha.h>
#include <array>
#include <memory>
#include <string>

constexpr unsigned Slots = 20480, Repeats = 3;
constexpr uint16_t Poison = 0x7f7f;
constexpr size_t WeightBytes = size_t(Experts) * M * RowBytes;
using OracleRows = std::array<std::array<unsigned char, RowBytes>, 32>;
struct Bank {
    unsigned ordinal = 0, slots = 0, offset = G;
    std::vector<uint32_t> counts;
    std::vector<int32_t> bounds, rows, expert;
    std::array<std::vector<int32_t>, Repeats> source, partition;
    lie_qwen_route_tail16_plan plan{};
    uint32_t down = 0; size_t map_tiles = 0;
    unsigned char *weights = nullptr;
    int32_t *tiles[2]{}, *device_bounds = nullptr, *device_rows = nullptr;
    uint16_t *output[2]{};
    std::vector<uint16_t> canonical;
    unsigned reference = 0;
    OracleRows oracle[2]{};
    std::array<unsigned char, SHA256_DIGEST_LENGTH> weight_sha{};
    size_t values() const { return size_t(slots + 13) * M + 2 * G + 1; }
};
struct Graph { hipGraph_t graph = nullptr; hipGraphExec_t replay = nullptr; };

static std::array<unsigned char, SHA256_DIGEST_LENGTH> digest(const void *p, size_t n) {
    std::array<unsigned char, SHA256_DIGEST_LENGTH> d{};
    need(SHA256(static_cast<const unsigned char *>(p), n, d.data()), "Weight SHA256 failed");
    return d;
}
static std::string hex_digest(const void *p, size_t n) {
    auto d = digest(p, n); std::string s;
    for (unsigned char c : d) { char h[3]; std::snprintf(h, sizeof(h), "%02x", unsigned(c)); s += h; }
    return s;
}
static void bank_record(const Bank &b, unsigned mode, const uint16_t *x, const float *inv) {
    std::printf("{\"bank\":%u,\"mode\":%u,\"down_tiles\":%u,\"native_tiles\":%u,\"tail_tiles\":%u,\"map_tiles\":%zu,\"padded_rows\":%zu,\"weights\":%llu,\"input\":%llu,\"inverse\":%llu,\"bounds\":%llu,\"rows\":%llu,\"tiles_native\":%llu,\"tiles_partition\":%llu,\"output_native\":%llu,\"output_candidate\":%llu,\"bounds_sha256\":\"%s\",\"rows_sha256\":\"%s\",\"map_native_sha256\":\"%s\",\"map_partition_sha256\":\"%s\"}\n",
        b.ordinal, mode, b.down, b.plan.native_tiles, b.plan.tail_tiles, b.map_tiles, b.rows.size(),
        (unsigned long long)(uintptr_t)(b.weights + G), (unsigned long long)(uintptr_t)(x + G),
        (unsigned long long)(uintptr_t)(inv + G), (unsigned long long)(uintptr_t)b.device_bounds,
        (unsigned long long)(uintptr_t)b.device_rows, (unsigned long long)(uintptr_t)b.tiles[0],
        (unsigned long long)(uintptr_t)b.tiles[1], (unsigned long long)(uintptr_t)(b.output[0] + b.offset),
        (unsigned long long)(uintptr_t)(b.output[1] + b.offset), hex_digest(b.bounds.data(), b.bounds.size() * 4).c_str(),
        hex_digest(b.rows.data(), b.rows.size() * 4).c_str(), hex_digest(b.source[0].data(), b.map_tiles * 4).c_str(),
        hex_digest(b.partition[0].data(), b.map_tiles * 4).c_str());
}
static void layout(Bank &b, unsigned mode) {
    b.bounds.assign(Experts + 1, 0); b.rows.clear(); b.expert.assign(b.slots, -1);
    unsigned cursor = 0;
    for (unsigned e = 0; e < Experts; ++e) {
        const unsigned padded = (b.counts[e] + 15u) / 16u * 16u;
        for (unsigned local = 0; local < padded; ++local) {
            int32_t slot = -1;
            if (local < b.counts[e]) {
                slot = int32_t(lie_q2_tail16_slot(b.slots - 1u - cursor++, b.slots, mode));
                need(slot >= 0 && unsigned(slot) < b.slots && b.expert[slot] == -1, "Slot layout not bijective");
                b.expert[slot] = int32_t(e);
            }
            b.rows.push_back(slot);
        }
        b.bounds[e + 1] = int32_t(b.rows.size());
    }
    need(cursor == b.slots && std::all_of(b.expert.begin(), b.expert.end(), [](int32_t e){ return e >= 0; }), "Incomplete slot layout");
}
static void prepare(Bank &b, unsigned arm, unsigned repeat) {
    need(arm < 2 && repeat < Repeats, "Invalid preparation arm/repeat");
    auto &source = b.source[repeat];
    if (b.ordinal) {
        lie_qwen_route_state state{}; size_t length = 0;
        need(lie_qwen_route_prepare(b.counts.data(), Experts, 2048, 10, true,
            source.data(), source.size(), &state, &length), "Original C17 route refused");
        need(state.tile_rows == 48 && state.down_tiles == b.down && length == b.map_tiles &&
            length == lie_real_maps[b.ordinal - 1].size &&
            !std::memcmp(source.data(), lie_real_maps[b.ordinal - 1].data, length * 4), "Original captured map differs");
    }
    if (arm) {
        const lie_qwen_route_tail16_request request{b.ordinal ? 2048u : b.slots,
            b.ordinal ? 10u : 1u, 48, b.down};
        lie_qwen_route_tail16_plan p{};
        need(lie_qwen_route_tail16_prepare(&request, b.counts.data(), Experts,
            source.data(), b.map_tiles, b.partition[repeat].data(), b.partition[repeat].size(), &p), "Tail16 metadata refused");
        need(p.native_tiles == b.plan.native_tiles && p.tail_tiles == b.plan.tail_tiles &&
            p.tail_offset == b.plan.tail_offset && !p.signed_index_fallback_tiles, "Changed partition geometry");
    }
}
static lie_qwen_routed_request request(const Bank &b, unsigned arm, unsigned part) {
    return {LIE_QWEN_ROUTED_Q2_SCALED_HALF, 10, arm && part ? 16u : 48u,
        !arm ? b.down : part ? b.plan.tail_tiles : b.plan.native_tiles, M, K, false};
}
static lie_qwen_routed_bindings binding(const Bank &b, const uint16_t *x,
                                       const float *inverse, unsigned arm, unsigned part) {
    return {b.weights + G, nullptr, x + G, inverse + G, nullptr,
        b.tiles[arm] + (arm && part ? b.plan.tail_offset : 0), b.device_bounds,
        b.device_rows, b.device_rows, nullptr, b.output[arm] + b.offset};
}
static void launch(const Bank &b, const uint16_t *x, const float *inv, unsigned arm, hipStream_t stream) {
    for (unsigned part = 0; part < (arm ? 2u : 1u); ++part) {
        auto r = request(b, arm, part); if (!r.tiles) continue;
        auto args = binding(b, x, inv, arm, part);
        need(lie_hip_qwen_routed(&r, &args, stream), "Original numerical entry refused");
    }
}
static void blank(const Bank &b, hipStream_t stream) {
    for (unsigned arm = 0; arm < 2; ++arm) ck(hipMemsetAsync(b.output[arm], 0x7f, b.values() * 2, stream));
}
static void allocate(Device &d, Bank &b) {
    for (unsigned arm = 0; arm < 2; ++arm) {
        b.tiles[arm] = d.take<int32_t>(b.map_tiles);
        b.output[arm] = d.take<uint16_t>(b.values());
    }
    b.device_bounds = d.take<int32_t>(b.bounds.size());
    b.device_rows = d.take<int32_t>(b.rows.size());
}
static void upload(Device &d, Bank &b) {
    put(b.device_bounds, b.bounds); put(b.device_rows, b.rows);
    for (unsigned arm = 0; arm < 2; ++arm) {
        prepare(b, arm, 0);
        const auto &map = arm ? b.partition[0] : b.source[0];
        ck(hipMemcpyAsync(b.tiles[arm], map.data(), b.map_tiles * 4, hipMemcpyHostToDevice, d.stream));
    }
    ck(hipStreamSynchronize(d.stream));
}
static void graph_binding(hipGraph_t graph, hipStream_t stream, const std::string &label,
    const std::vector<Bank *> &banks, const uint16_t *x, const float *inv, int arm_only) {
    size_t expected = 0;
    for (const Bank *b : banks) for (unsigned arm = 0; arm < 2; ++arm) {
        if (arm_only >= 0 && arm != unsigned(arm_only)) continue;
        expected += !arm ? 1u : unsigned(b->plan.native_tiles > 0) + unsigned(b->plan.tail_tiles > 0);
    }
    size_t nodes = 0, roots = 0, edges = 0;
    ck(hipGraphGetNodes(graph, nullptr, &nodes)); ck(hipGraphGetRootNodes(graph, nullptr, &roots));
    ck(hipGraphGetEdges(graph, nullptr, nullptr, &edges));
    need(nodes == expected && roots == 1 && edges == nodes - 1, "Graph extent/root/edge count differs");
    hipGraphNode_t node{}; ck(hipGraphGetRootNodes(graph, &node, &roots));
    unsigned index = 0;
    for (const Bank *b : banks) for (unsigned arm = 0; arm < 2; ++arm) {
        if (arm_only >= 0 && arm != unsigned(arm_only)) continue;
        for (unsigned part = 0; part < (arm ? 2u : 1u); ++part) {
            auto r = request(*b, arm, part); if (!r.tiles) continue;
            auto args = binding(*b, x, inv, arm, part);
            hipGraphNodeType type{}; ck(hipGraphNodeGetType(node, &type)); need(type == hipGraphNodeTypeKernel, "Non-kernel graph node");
            hipKernelNodeParams p{}; ck(hipGraphKernelNodeGetParams(node, &p));
            const char *name = hipKernelNameRefByPtr(p.func, stream);
            const char *symbol = r.tile_rows == 16 ? LIE_Q2_NATIVE16_SYMBOL : LIE_Q2_NATIVE48_SYMBOL;
            need(name && !std::strcmp(name, symbol), "Wrong actual original numerical symbol");
            const uint32_t grid[] = {p.gridDim.x, p.gridDim.y, p.gridDim.z};
            const uint32_t block[] = {p.blockDim.x, p.blockDim.y, p.blockDim.z};
            need(lie_q2_tail16_graph_node(&r, &args, const_cast<const void *const *>(p.kernelParams), 12, grid, block, p.sharedMemBytes), "Graph full argument binding differs");
            std::printf("{\"graph_node\":\"%s\",\"index\":%u,\"ordinal\":%u,\"arm\":%u,\"part\":%u,\"symbol\":\"%s\",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"dynamic_lds\":%u,\"arguments\":[", label.c_str(), index, b->ordinal, arm, part, name, grid[0], grid[1], grid[2], block[0], block[1], block[2], p.sharedMemBytes);
            for (unsigned i = 0; i < 12; ++i) { uint64_t v = 0; std::memcpy(&v, p.kernelParams[i], 8); std::printf("%s%llu", i ? "," : "", (unsigned long long)v); }
            std::printf("]}\n");
            size_t next = 0; ck(hipGraphNodeGetDependentNodes(node, nullptr, &next));
            need(next == (index + 1 == nodes ? 0u : 1u), "Graph chain differs");
            if (next) { hipGraphNode_t n{}; ck(hipGraphNodeGetDependentNodes(node, &n, &next)); node = n;
                std::printf("{\"graph_edge\":\"%s\",\"from\":%u,\"to\":%u}\n", label.c_str(), index, index + 1); }
            ++index;
        }
    }
    std::printf("{\"graph_binding\":\"%s\",\"nodes\":%zu,\"edges\":%zu,\"explicit_arguments\":%zu}\n", label.c_str(), nodes, edges, nodes * 12);
}
static void capture(Device &d, std::vector<Graph> &owned, const std::vector<Bank *> &banks,
    const uint16_t *x, const float *inv, int arm_only, const std::string &label) {
    owned.emplace_back(); Graph &g = owned.back();
    ck(hipStreamBeginCapture(d.stream, hipStreamCaptureModeGlobal));
    for (const Bank *b : banks) for (unsigned a = 0; a < 2; ++a)
        if (arm_only < 0 || a == unsigned(arm_only)) launch(*b, x, inv, a, d.stream);
    ck(hipStreamEndCapture(d.stream, &g.graph));
    graph_binding(g.graph, d.stream, label, banks, x, inv, arm_only);
    ck(hipGraphInstantiate(&g.replay, g.graph, nullptr, nullptr, 0));
}
static std::vector<unsigned char> weights(unsigned ordinal) {
    uint32_t seed = 0x936512ab ^ (ordinal * 0x9e3779b9u);
    std::vector<unsigned char> w(WeightBytes + 2 * G, 0x5a);
    for (size_t row = 0; row < size_t(Experts) * M; ++row) for (unsigned sb = 0; sb < 3; ++sb) {
        auto *p = w.data() + G + row * RowBytes + sb * 84;
        for (unsigned j = 0; j < 80; ++j) p[j] = static_cast<unsigned char>(word(seed));
        uint16_t d = half_bits((row % 11 == 0 ? 0.f : row & 1 ? -1.f : 1.f) * float(row % 31 + 1) * .000317f);
        uint16_t mn = half_bits(float((row + sb) % 23 + 1) * .000193f);
        std::memcpy(p + 80, &d, 2); std::memcpy(p + 82, &mn, 2);
    }
    return w;
}

int main(int argc, char **argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--build-info")) {
        std::puts("{\"synthetic\":true,\"model_inference\":false,\"operator\":\"q2-native-tail16\",\"target\":\"gfx1151\",\"captured_routes\":48,\"weight_banks\":48,\"performance_assessed\":false}"); return 0;
    }
    if (argc != 3 || std::strcmp(argv[1], "--qualify")) return 2;
    int fd = open(argv[2], O_CREAT | O_EXCL | O_WRONLY, 0600); if (fd < 0) return 2;
    gzFile archive = gzdopen(fd, "wb1"); if (!archive) { close(fd); return 2; }
    std::ofstream witness(std::string(argv[2]) + ".witness.jsonl"); witness.precision(17);
    Device d; std::vector<Graph> graphs; std::vector<Bank> banks(48);
    bool passed = false, all_closed = true; unsigned cases = 0, full_pairs = 0, timed_refs = 0, timings = 0, refusals = 0;
    try {
        hipDeviceProp_t prop{}; ck(hipGetDeviceProperties(&prop, 0));
        need(!std::strncmp(prop.gcnArchName, "gfx1151", 7) && prop.warpSize == 32, "Wrong target");
        ck(hipStreamCreate(&d.stream));
        std::printf("{\"workload\":\"q2-native-tail16\",\"capture_sha256\":\"%s\",\"weight_banks\":48,\"slot_modes\":2,\"new_quantization\":false,\"model_inference\":false}\n", lie_real_route_data_sha256);
        std::vector<uint16_t> hx(size_t(Slots) * K + 2 * G, 0x3555); uint32_t seed = 0x58433321;
        for (size_t i = G; i < hx.size() - G; ++i) hx[i] = half_bits(float(int(word(seed) % 257) - 128) / 64.f);
        const auto original_x = hx; auto *x = d.take<uint16_t>(hx.size()); put(x, hx);
        std::vector<float> inv(Slots + 2 * G, 17.5f);
        for (unsigned i = 0; i < Slots; ++i) inv[G + i] = (i % 7 == 0 ? -1.f : 1.f) * (i % 3 == 0 ? .5f : i % 3 == 1 ? 1.f : 2.f);
        auto *inverse = d.take<float>(inv.size()); put(inverse, inv);
        auto metadata = [&](Bank &b) {
            lie_qwen_route_tail16_request r{b.ordinal ? 2048u : b.slots, b.ordinal ? 10u : 1u, 48, b.down};
            need(lie_qwen_route_tail16_prepare(&r, b.counts.data(), Experts, b.source[0].data(), b.map_tiles,
                b.partition[0].data(), b.partition[0].size(), &b.plan), "Initial metadata refused");
        };
        std::vector<unsigned char> corner_weights;
        for (unsigned i = 0; i < 48; ++i) {
            auto &b = banks[i]; b.ordinal = i + 1; b.slots = Slots;
            b.counts.assign(lie_real_counts[i], lie_real_counts[i] + Experts);
            auto f = std::make_unique<lie_iq2_real_fixture>();
            need(lie_iq2_real_fixture_make(b.counts.data(), i + 1, 0, f.get()), "Real count fixture refused");
            b.down = f->route.down_tiles; b.map_tiles = f->map_tiles;
            for (unsigned it = 0; it < Repeats; ++it) {
                b.source[it].assign(f->map, f->map + f->map_tiles);
                b.partition[it].resize(f->map_tiles);
            }
            layout(b, 0); metadata(b); allocate(d, b);
            auto w = weights(i + 1); b.weight_sha = digest(w.data(), w.size());
            b.weights = d.take<unsigned char>(w.size()); put(b.weights, w);
            for (unsigned mode = 0; mode < 2; ++mode) {
                layout(b, mode);
                for (unsigned j = 0; j < 32; ++j) {
                    unsigned slot = j * 9973u % Slots, row = (j * 67u + 13) % M;
                    std::memcpy(b.oracle[mode][j].data(), w.data() + G + (size_t(b.expert[slot]) * M + row) * RowBytes, RowBytes);
                }
            }
            if (!i) corner_weights = std::move(w);
        }
        auto verify = [&](Bank &b, unsigned mode, const char *kind, bool reference, bool zero) {
            auto a = get(b.output[0], b.values()), c = get(b.output[1], b.values());
            need(a == c, "Complete native16/native48 arrays differ");
            if (reference) {
                need(a == b.canonical, "Timed arrays differ from canonical full output");
                const uint64_t h[] = {cases, b.slots, 0, 0, b.reference}; bytes(archive, h, sizeof(h)); ++timed_refs;
                std::printf("{\"case\":%u,\"kind\":\"reference\",\"ordinal\":%u,\"mode\":%u,\"reference\":%u,\"exact_bits\":true}\n", cases++, b.ordinal, mode, b.reference); return;
            }
            pair(archive, cases, b.slots, a, c); ++full_pairs; double peak = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                if (i < b.offset || i >= b.offset + size_t(b.slots) * M) need(a[i] == Poison, "Guard/inactive write");
                else { need(a[i] != Poison && std::isfinite(value(a[i])), "Missing/nonfinite output"); peak = std::max(peak, double(std::abs(value(a[i])))); if (zero) need(!(a[i] & 0x7fff), "Zero-input case nonzero"); }
            }
            double err = 0, norm = 0, maximum = 0;
            for (unsigned j = 0; j < 32; ++j) {
                unsigned slot = j * 9973u % b.slots, row = (j * 67u + 13) % M;
                const auto *w = b.ordinal ? b.oracle[mode][j].data() : corner_weights.data() + G + (size_t(b.expert[slot]) * M + row) * RowBytes;
                double expected = 0;
                for (unsigned k = 0; k < K; ++k) expected += double(decode(w, k)) * double(value(hx[G + size_t(slot) * K + k]));
                expected *= inv[G + slot]; const uint16_t bits = a[b.offset + size_t(slot) * M + row];
                double e = double(value(bits)) - expected; err += e * e; norm += expected * expected; maximum = std::max(maximum, std::abs(e));
                witness << "{\"case\":" << cases << ",\"slot\":" << slot << ",\"row\":" << row << ",\"offset\":" << b.offset << ",\"inverse\":" << inv[G + slot] << ",\"output_bits\":" << bits << ",\"weights\":[";
                for (unsigned q = 0; q < RowBytes; ++q) { if (q) witness << ','; witness << unsigned(w[q]); }
                witness << "],\"input_bits\":[";
                for (unsigned q = 0; q < K; ++q) { if (q) witness << ','; witness << hx[G + size_t(slot) * K + q]; }
                witness << "]}\n";
            }
            const double rms = std::sqrt(err / std::max(norm, 1e-30)), rel = maximum / std::max(peak, 1e-30);
            need(rms <= .002 && rel <= .002, "Encoded FP64 oracle rejected");
            if (!std::strcmp(kind, "changed_graph")) need(a != b.canonical, "Graph ignored changed input");
            else { b.canonical = a; b.reference = cases; }
            std::printf("{\"case\":%u,\"kind\":\"%s\",\"ordinal\":%u,\"mode\":%u,\"slots\":%u,\"offset\":%u,\"values\":%zu,\"exact_bits\":true,\"guards\":true,\"zero\":%s,\"fp64_samples\":32,\"fp64_relative_rms\":%.17g,\"fp64_relative_peak\":%.17g}\n", cases++, kind, b.ordinal, mode, b.slots, b.offset, b.values(), zero ? "true" : "false", rms, rel);
        };
        const std::vector<std::vector<unsigned>> corners = {{1}, {17}, {33}, {49}, {16,32,48,64,0}, {0,1,15,16,17,31,32,33,47,48,49,63,64,65,96,97,127,128,129}, {1,17,49}};
        for (unsigned i = 0; i < corners.size(); ++i) {
            Bank b; b.slots = std::accumulate(corners[i].begin(), corners[i].end(), 0u); b.offset = G + (i == 5);
            b.counts.assign(Experts, 0); std::copy(corners[i].begin(), corners[i].end(), b.counts.begin()); layout(b, 0);
            for (unsigned e = 0; e < Experts; ++e) for (unsigned row = 0; row < (b.counts[e] + 15u) / 16u * 16u; row += 48) b.source[0].push_back(int32_t(e | ((row / 48u) << 16)));
            b.down = unsigned(b.source[0].size()); b.map_tiles = b.source[0].size();
            for (unsigned it = 0; it < Repeats; ++it) { b.source[it] = b.source[0]; b.partition[it].resize(b.map_tiles); }
            metadata(b); b.weights = banks[0].weights; allocate(d, b); upload(d, b); blank(b, d.stream);
            if (i + 1 == corners.size()) { std::fill(hx.begin() + G, hx.end() - G, 0); put(x, hx); }
            launch(b, x, inverse, 0, d.stream); launch(b, x, inverse, 1, d.stream); ck(hipStreamSynchronize(d.stream));
            verify(b, 0, "corner", false, i + 1 == corners.size());
            if (!i) {
                blank(b, d.stream); ck(hipStreamSynchronize(d.stream));
                auto r = request(b, 0, 0); auto args = binding(b, x, inverse, 0, 0);
                for (unsigned bad = 0; bad < 11; ++bad) {
                    auto q = r; auto a = args;
                    switch (bad) { case 0:q.k=768;break;case 1:q.tile_rows=32;break;case 2:q.tiles=0;break;case 3:q.storage_type=8;break;case 4:q.packed=true;break;case 5:a.inverse=nullptr;break;case 6:a.output_half=nullptr;break;case 7:a.weights=nullptr;break;case 8:a.input=nullptr;break;case 9:a.bounds=nullptr;break;case 10:a.rows_out=nullptr;break; }
                    need(!lie_hip_qwen_routed(&q, &a, d.stream), "Invalid borrowed binding accepted"); ++refusals;
                }
                ck(hipStreamSynchronize(d.stream)); for (uint16_t v : get(b.output[0], b.values())) need(v == Poison, "Refused launch wrote output");
            }
        }
        hx = original_x; put(x, hx);
        std::vector<Bank *> all; for (auto &b : banks) all.push_back(&b);
        for (unsigned mode = 0; mode < 2; ++mode) {
            for (auto &b : banks) { layout(b, mode); upload(d, b); blank(b, d.stream); bank_record(b, mode, x, inverse); }
            ck(hipStreamSynchronize(d.stream));
            const size_t first_graph = graphs.size();
            for (unsigned arm = 0; arm < 2; ++arm) capture(d, graphs, all, x, inverse, int(arm), "all-" + std::to_string(mode) + "-" + std::to_string(arm));
            for (unsigned arm = 0; arm < 2; ++arm) ck(hipGraphLaunch(graphs[first_graph + arm].replay, d.stream));
            ck(hipStreamSynchronize(d.stream));
            for (auto &b : banks) verify(b, mode, "real_graph", false, false);
            if (!mode) {
                Bank &b = banks[23]; capture(d, graphs, {&b}, x, inverse, -1, "changed");
                for (unsigned pass = 0; pass < 3; ++pass) {
                    for (size_t i = G; i < hx.size() - G; ++i) hx[i] = half_bits(value(hx[i]) * -.5f + float(pass + 1) / 16.f);
                    put(x, hx); blank(b, d.stream); ck(hipGraphLaunch(graphs.back().replay, d.stream)); ck(hipStreamSynchronize(d.stream)); verify(b, mode, "changed_graph", false, false);
                }
                hx = original_x; put(x, hx);
            }
            for (unsigned route = 0; route < 2; ++route) {
                auto timed = [&](unsigned arm) {
                    ck(hipStreamSynchronize(d.stream)); const auto start = std::chrono::steady_clock::now();
                    for (unsigned it = 0; it < Repeats; ++it) {
                        if (route) ck(hipGraphLaunch(graphs[first_graph + arm].replay, d.stream));
                        else for (auto &b : banks) {
                            prepare(b, arm, it); const auto &map = arm ? b.partition[it] : b.source[it];
                            ck(hipMemcpyAsync(b.tiles[arm], map.data(), b.map_tiles * 4, hipMemcpyHostToDevice, d.stream));
                            launch(b, x, inverse, arm, d.stream);
                        }
                    }
                    ck(hipGetLastError()); ck(hipStreamSynchronize(d.stream));
                    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - start).count() / Repeats;
                };
                for (unsigned sample = 0; sample < 8; ++sample) {
                    for (auto &b : banks) blank(b, d.stream); ck(hipStreamSynchronize(d.stream));
                    double ms[2]{}; ms[sample % 2] = timed(sample % 2); ms[1 - sample % 2] = timed(1 - sample % 2);
                    const unsigned first = cases;
                    for (auto &b : banks) verify(b, mode, "reference", true, false);
                    std::printf("{\"timing\":true,\"mode\":%u,\"route\":\"%s\",\"sample\":%u,\"warmup\":%s,\"first_arm\":%u,\"passes\":%u,\"operators_per_pass\":48,\"native_ms\":%.17g,\"candidate_ms\":%.17g,\"reference_first_case\":%u,\"verified_operators\":48}\n", mode, route ? "prepared_graph_wall" : "prepare_upload_eager_wall", sample, sample < 2 ? "true" : "false", sample % 2, Repeats, ms[0], ms[1], first); ++timings;
                }
            }
            for (const auto &b : banks) {
                need(get(b.device_rows, b.rows.size()) == b.rows && get(b.device_bounds, b.bounds.size()) == b.bounds, "Borrowed slot/bounds changed");
                need(get(b.tiles[0], b.map_tiles) == b.source[0] && get(b.tiles[1], b.map_tiles) == b.partition[0], "Borrowed maps changed");
            }
        }
        need(get(x, hx.size()) == original_x && get(inverse, inv.size()) == inv, "Borrowed input/inverse changed");
        for (const auto &b : banks) { auto w = get(b.weights, WeightBytes + 2 * G); need(digest(w.data(), w.size()) == b.weight_sha, "Original encoded synthetic weights changed"); }
        witness.flush(); need(bool(witness), "FP64 witness write failed");
        passed = full_pairs == 106 && timed_refs == 1536 && cases == 1642 && graphs.size() == 5 && timings == 32 && refusals == 11;
    } catch (const std::exception &e) { std::fprintf(stderr, "Q2 native tail16 fixture: %s\n", e.what()); }
    all_closed = hipDeviceSynchronize() == hipSuccess && all_closed;
    for (auto it = graphs.rbegin(); it != graphs.rend(); ++it) {
        if (it->replay && hipGraphExecDestroy(it->replay) != hipSuccess) all_closed = false;
        if (it->graph && hipGraphDestroy(it->graph) != hipSuccess) all_closed = false;
    }
    all_closed = d.close() && all_closed;
    const bool archive_closed = gzclose(archive) == Z_OK;
    std::printf("{\"complete\":%s,\"cases\":%u,\"full_array_pairs\":%u,\"timed_references\":%u,\"graphs\":%zu,\"timings\":%u,\"refusals\":%u,\"closed\":%s,\"archive_closed\":%s,\"model_inference\":false}\n", passed ? "true" : "false", cases, full_pairs, timed_refs, graphs.size(), timings, refusals, all_closed ? "true" : "false", archive_closed ? "true" : "false");
    return passed && all_closed && archive_closed ? 0 : 1;
}
