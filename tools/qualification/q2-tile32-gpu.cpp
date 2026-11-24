// SPDX-License-Identifier: MIT
// Complete synthetic original-operand width comparison; never model throughput.
#include "q2-probe-common.hpp"
#include "q2-full-array-proof.hpp"
#include "q2-tile32-probe.h"
#include "q2-tile32-graph.h"
#include "q2-tile32-symbols.h"
#include <array>
#include <iomanip>
#include <set>

namespace {
struct HostMap {
    std::vector<int32_t> bounds, rows, expert, tiles[2];
    unsigned slots = 0;
};

HostMap make_map(const std::vector<unsigned>& counts) {
    need(counts.size() <= 512, "Too many fixture experts");
    HostMap h;
    h.slots = std::accumulate(counts.begin(), counts.end(), 0u);
    need(h.slots && h.slots <= 20480, "Invalid fixture slot extent");
    h.bounds.resize(513); h.expert.resize(h.slots);
    unsigned cursor = 0;
    for (unsigned e = 0; e < 512; ++e) {
        const unsigned live = e < counts.size() ? counts[e] : 0;
        need(live <= 2048, "Fixture expert exceeds token bound");
        const unsigned padded = (live + 15) / 16 * 16;
        h.bounds[e + 1] = h.bounds[e] + int32_t(padded);
        for (unsigned at = 0; at < padded; at += 48)
            h.tiles[0].push_back(int32_t(e | ((at / 48) << 16)));
        for (unsigned at = 0; at < padded; ++at) {
            const int32_t slot = at < live ? int32_t(h.slots - 1 - cursor++) : -1;
            h.rows.push_back(slot);
            if (slot >= 0) h.expert[unsigned(slot)] = int32_t(e);
        }
    }
    h.tiles[1].resize(LIE_Q2_T32_MAX_TILES);
    uint32_t n = 0;
    need(lie_q2_tile32_map_make(h.bounds.data(), h.bounds.size(), h.tiles[1].data(),
        h.tiles[1].size(), &n), "C17 width map refused");
    h.tiles[1].resize(n);
    need(cursor == h.slots && !h.tiles[0].empty() && n, "Incomplete slot map");
    return h;
}

struct Graphs {
    std::vector<hipGraph_t> graphs;
    std::vector<hipGraphExec_t> execs;
    template<class F> hipGraphExec_t capture(hipStream_t stream, F launch) {
        ck(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        launch();
        hipGraph_t graph = nullptr;
        ck(hipStreamEndCapture(stream, &graph)); graphs.push_back(graph);
        hipGraphExec_t exec = nullptr;
        ck(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0)); execs.push_back(exec);
        return exec;
    }
    bool close() {
        bool ok = true;
        for (auto exec : execs) if (hipGraphExecDestroy(exec) != hipSuccess) ok = false;
        for (auto graph : graphs) if (hipGraphDestroy(graph) != hipSuccess) ok = false;
        execs.clear(); graphs.clear(); return ok;
    }
};

struct Events {
    hipEvent_t begin = nullptr, end = nullptr;
    void create() { ck(hipEventCreate(&begin)); ck(hipEventCreate(&end)); }
    bool close() {
        bool ok = true;
        if (begin && hipEventDestroy(begin) != hipSuccess) ok = false;
        if (end && hipEventDestroy(end) != hipSuccess) ok = false;
        begin = end = nullptr; return ok;
    }
};

bool named(const char *name, const char *const *pin) {
    return name && (!std::strcmp(name, pin[0]) || !std::strcmp(name, pin[1]));
}

void inspect(hipGraph_t graph, hipStream_t stream, const char *label,
        const lie_qwen_routed_request request[2], const lie_qwen_routed_bindings binding[2],
        uint32_t *map_count, const std::set<unsigned>& roles,
        const std::set<std::pair<unsigned, unsigned>>& expected_edges) {
    size_t n = 0; ck(hipGraphGetNodes(graph, nullptr, &n));
    need(n == roles.size(), "Captured graph node extent differs");
    std::vector<hipGraphNode_t> nodes(n); ck(hipGraphGetNodes(graph, nodes.data(), &n));
    std::array<hipGraphNode_t, 3> by_role{};
    for (auto node : nodes) {
        hipGraphNodeType type{}; ck(hipGraphNodeGetType(node, &type));
        need(type == hipGraphNodeTypeKernel, "Unexpected captured node type");
        hipKernelNodeParams p{}; ck(hipGraphKernelNodeGetParams(node, &p));
        const char *name = hipKernelNameRefByPtr(p.func, stream);
        const unsigned role = named(name, kQ2T32_parent) ? 0 :
            named(name, kQ2T32_candidate) ? 1 : named(name, kQ2T32_preparation) ? 2 : 3;
        need(role < 3 && roles.contains(role) && !by_role[role], "Wrong captured function");
        by_role[role] = node;
        const uint32_t grid[] = {p.gridDim.x, p.gridDim.y, p.gridDim.z};
        const uint32_t block[] = {p.blockDim.x, p.blockDim.y, p.blockDim.z};
        const unsigned arguments = role == 2 ? 4 : 12;
        need(p.kernelParams, "Captured argument array missing");
        const void *args[12]{};
        for (unsigned i = 0; i < arguments; ++i) args[i] = p.kernelParams[i];
        const bool valid = role == 2 ? lie_q2_tile32_graph_map(binding[1].bounds,
            const_cast<int32_t *>(binding[1].tiles), map_count, request[1].tiles,
            args, 4, grid, block, p.sharedMemBytes) :
            lie_q2_tile32_graph_matrix(role == 1, request + role, binding + role,
                args, 12, grid, block, p.sharedMemBytes);
        need(valid, "Actual captured shape or borrowed argument differs");
        std::printf("{\"graph_node\":true,\"graph\":\"%s\",\"role\":%u,\"symbol\":\"%s\",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"dynamic_lds\":%zu,\"arguments\":[",
            label, role, name, grid[0], grid[1], grid[2], block[0], block[1], block[2], size_t(p.sharedMemBytes));
        for (unsigned i = 0; i < arguments; ++i) {
            uint64_t value = 0; std::memcpy(&value, args[i], role == 2 && i == 3 ? 4 : 8);
            std::printf("%s%llu", i ? "," : "", (unsigned long long)value);
        }
        std::puts("]}");
    }
    size_t edge_count = 0; ck(hipGraphGetEdges(graph, nullptr, nullptr, &edge_count));
    need(edge_count == expected_edges.size(), "Captured graph edge count differs");
    std::vector<hipGraphNode_t> from(edge_count), to(edge_count);
    if (edge_count) ck(hipGraphGetEdges(graph, from.data(), to.data(), &edge_count));
    std::set<std::pair<unsigned, unsigned>> edges;
    for (size_t i = 0; i < edge_count; ++i) {
        const unsigned a = unsigned(std::find(by_role.begin(), by_role.end(), from[i]) - by_role.begin());
        const unsigned b = unsigned(std::find(by_role.begin(), by_role.end(), to[i]) - by_role.begin());
        need(a < 3 && b < 3 && edges.emplace(a, b).second, "Invalid captured edge");
    }
    need(edges == expected_edges, "Captured dependency differs");
    std::printf("{\"graph_edges\":true,\"graph\":\"%s\",\"edges\":[", label);
    unsigned at = 0;
    for (const auto& [a, b] : edges) std::printf("%s[%u,%u]", at++ ? "," : "", a, b);
    std::puts("]}");
}
} // namespace

int main(int argc, char **argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--build-info")) {
        std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"q2-tile32\",\"timing_route\":\"captured_graph_GPU_events\",\"performance_assessed\":false}");
        return 0;
    }
    if (argc != 3 || std::strcmp(argv[1], "--qualify")) return 2;
    const int fd = open(argv[2], O_CREAT | O_EXCL | O_WRONLY, 0600);
    if (fd < 0) return 2;
    gzFile out = gzdopen(fd, "wb1"); if (!out) { close(fd); return 2; }
    std::ofstream witness(std::string(argv[2]) + ".witness.jsonl"); witness << std::setprecision(17);
    Device weights; bool passed = false, all_closed = true;
    unsigned cases = 0, graph_replays = 0, timings = 0, refusals = 0, map_negative = 0;
    try {
        hipDeviceProp_t properties{}; ck(hipGetDeviceProperties(&properties, 0));
        need(!std::strncmp(properties.gcnArchName, "gfx1151", 7) && properties.warpSize == 32, "Wrong Q2 target");
        uint32_t seed = 0x936512ab;
        std::vector<unsigned char> hw(size_t(Experts) * M * RowBytes + 2 * G, 0x5a);
        for (size_t row = 0; row < size_t(Experts) * M; ++row) for (unsigned sb = 0; sb < 3; ++sb) {
            auto *p = hw.data() + G + row * RowBytes + sb * 84;
            for (unsigned j = 0; j < 80; ++j) p[j] = static_cast<unsigned char>(word(seed));
            const uint16_t d = half_bits((row % 11 == 0 ? 0.f : (row & 1 ? -1.f : 1.f)) * float(row % 31 + 1) * .000317f);
            const uint16_t mn = half_bits(float((row + sb) % 23 + 1) * .000193f);
            std::memcpy(p + 80, &d, 2); std::memcpy(p + 82, &mn, 2);
        }
        auto *dw = weights.take<unsigned char>(hw.size()); put(dw, hw);
        std::vector<std::vector<unsigned>> patterns = {{0, 1}, {15, 16, 17}, {31, 32, 33},
            {47, 48, 49}, {63, 64, 65}, {95, 96, 97}, {1, 129, 3, 64, 0}};
        patterns.emplace_back(512, 40);
        std::vector<unsigned> skew(512); const unsigned bands[] = {0, 1, 15, 17, 33, 49, 97};
        for (unsigned e = 0; e < 512; ++e) skew[e] = bands[e % 7];
        patterns.push_back(skew); patterns.push_back({1, 17, 49});
        patterns.push_back({1, 17, 49});
        std::vector<unsigned> last(512); last.back() = 33; patterns.push_back(last);
        std::vector<unsigned> max_rows(512); max_rows[17] = 2048; patterns.push_back(max_rows);
        for (unsigned pattern = 0; pattern < patterns.size(); ++pattern) {
            auto counts = patterns[pattern]; HostMap h = make_map(counts);
            const unsigned slots = h.slots;
            const size_t values = size_t(slots + 13) * M + 2 * G + 1;
            Device d; Graphs graphs; Events events; bool retirement_attempted = false;
            ck(hipStreamCreate(&d.stream));
            try {
                std::vector<uint16_t> hx(size_t(slots) * K);
                for (auto& v : hx) v = half_bits(pattern == 10 ? 0.f : float(int(word(seed) % 257) - 128) / 64.f);
                std::vector<float> inverse(slots);
                for (unsigned s = 0; s < slots; ++s) inverse[s] = (s % 7 == 0 ? -1.f : 1.f) * (s % 3 == 0 ? .5f : s % 3 == 1 ? 1.f : 2.f);
                auto *x = d.take<uint16_t>(hx.size()); auto *iv = d.take<float>(slots);
                auto *bounds = d.take<int32_t>(513); auto *rows = d.take<int32_t>(h.rows.size());
                int32_t *tile_base[2], *tiles[2];
                for (unsigned arm = 0; arm < 2; ++arm) { tile_base[arm] = d.take<int32_t>(h.tiles[arm].size() + 2 * G); tiles[arm] = tile_base[arm] + G; }
                auto *map_count = d.take<uint32_t>(1);
                auto *a = d.take<uint16_t>(values), *b = d.take<uint16_t>(values);
                put(x, hx); put(iv, inverse);
                lie_qwen_routed_request request[2] = {
                    {LIE_QWEN_ROUTED_Q2_SCALED_HALF, 10, 48, uint32_t(h.tiles[0].size()), M, K, false},
                    {LIE_QWEN_ROUTED_Q2_SCALED_HALF, 10, 32, uint32_t(h.tiles[1].size()), M, K, false}};
                lie_qwen_routed_bindings binding[2] = {
                    {dw + G, nullptr, x, iv, nullptr, tiles[0], bounds, rows, rows, nullptr, a + G},
                    {dw + G, nullptr, x, iv, nullptr, tiles[1], bounds, rows, rows, nullptr, b + G}};
                auto upload_maps = [&] {
                    put(bounds, h.bounds); put(rows, h.rows);
                    for (unsigned arm = 0; arm < 2; ++arm)
                        ck(hipMemset(tile_base[arm], 0x7f, (h.tiles[arm].size() + 2 * G) * sizeof(int32_t)));
                    put(tiles[0], h.tiles[0]); ck(hipMemset(map_count, 0x7f, sizeof(uint32_t)));
                };
                auto blank = [&] { ck(hipMemset(a, 0x7f, values * 2)); ck(hipMemset(b, 0x7f, values * 2)); };
                auto prepare = [&] { need(lie_qualify_q2_tile32_map_gpu(bounds, tiles[1], map_count, request[1].tiles, d.stream), "GPU map entry refused"); };
                auto native = [&] { need(lie_hip_qwen_routed(request, binding, d.stream), "Native matrix refused"); };
                auto candidate = [&] { need(lie_qualify_q2_tile32(request + 1, binding + 1, d.stream), "Private32 matrix refused"); };
                auto verify_map = [&] {
                    need(get(map_count, 1)[0] == h.tiles[1].size(), "GPU map count differs");
                    for (unsigned arm = 0; arm < 2; ++arm) {
                        const auto actual = get(tile_base[arm], h.tiles[arm].size() + 2 * G);
                        need(std::equal(h.tiles[arm].begin(), h.tiles[arm].end(), actual.begin() + G), "GPU descriptor order differs");
                        for (unsigned i = 0; i < G; ++i) need(actual[i] == int32_t(0x7f7f7f7f) && actual[actual.size() - 1 - i] == int32_t(0x7f7f7f7f), "GPU descriptor guard write");
                    }
                };
                auto verify = [&](bool graph) {
                    verify_map();
                    const auto proof = q2_full_array_proof(out, witness, a, b, values, G, slots, h.expert, hw, hx, inverse, cases);
                    std::printf("{\"case\":%u,\"pattern\":%u,\"slots\":%u,\"native_tiles\":%u,\"candidate_tiles\":%u,\"graph\":%s,\"values\":%zu,\"zero_input\":%s,\"exact_bits\":true,\"guards\":true,\"required_stores\":true,\"map_exact\":true,\"fp64_samples\":32,\"fp64_relative_rms\":%.12g,\"fp64_relative_peak\":%.12g}\n",
                        cases, pattern, slots, request[0].tiles, request[1].tiles, graph ? "true" : "false", values, pattern == 10 ? "true" : "false", proof[0], proof[1]);
                    ++cases; graph_replays += graph;
                };
                upload_maps(); blank(); native(); prepare(); candidate(); ck(hipStreamSynchronize(d.stream)); verify(false);
                if (pattern == 7 || pattern == 8) {
                    events.create();
                    const auto ng = graphs.capture(d.stream, native);
                    inspect(graphs.graphs.back(), d.stream, (std::to_string(pattern) + "-native").c_str(), request, binding, map_count, {0}, {});
                    const auto pg = graphs.capture(d.stream, candidate);
                    inspect(graphs.graphs.back(), d.stream, (std::to_string(pattern) + "-prepared").c_str(), request, binding, map_count, {1}, {});
                    const auto cg = graphs.capture(d.stream, [&] { prepare(); candidate(); });
                    inspect(graphs.graphs.back(), d.stream, (std::to_string(pattern) + "-complete").c_str(), request, binding, map_count, {1, 2}, {{2, 1}});
                    auto timed = [&](hipGraphExec_t graph) {
                        for (unsigned i = 0; i < 2; ++i) ck(hipGraphLaunch(graph, d.stream));
                        ck(hipStreamSynchronize(d.stream)); ck(hipEventRecord(events.begin, d.stream));
                        for (unsigned i = 0; i < 8; ++i) ck(hipGraphLaunch(graph, d.stream));
                        ck(hipEventRecord(events.end, d.stream)); ck(hipEventSynchronize(events.end));
                        float ms = 0; ck(hipEventElapsedTime(&ms, events.begin, events.end));
                        need(std::isfinite(ms) && ms > 0, "Invalid GPU event timing"); return double(ms) / 8;
                    };
                    for (unsigned scope = 0; scope < 2; ++scope) for (unsigned sample = 0; sample < 8; ++sample) {
                        blank(); double times[2]{};
                        for (unsigned order = 0; order < 2; ++order) {
                            const unsigned arm = order ^ (sample & 1);
                            times[arm] = timed(arm ? (scope ? cg : pg) : ng);
                        }
                        const unsigned check_case = cases; verify(false); ++timings;
                        std::printf("{\"timing\":true,\"pattern\":%u,\"scope\":\"%s\",\"sample\":%u,\"warmup\":%s,\"order\":\"%s\",\"repeats\":8,\"conditioning_calls\":2,\"case\":%u,\"native_ms\":%.12g,\"candidate_ms\":%.12g,\"route\":\"captured_graph_GPU_events\"}\n",
                            pattern, scope ? "complete" : "prepared", sample, sample < 2 ? "true" : "false", sample & 1 ? "BA" : "AB", check_case, times[0], times[1]);
                    }
                    if (pattern == 8) {
                        const auto both = graphs.capture(d.stream, [&] { native(); prepare(); candidate(); });
                        inspect(graphs.graphs.back(), d.stream, "paired", request, binding, map_count, {0, 1, 2}, {{0, 2}, {2, 1}});
                        for (unsigned pass = 0; pass < 3; ++pass) {
                            if (pass == 0) { for (auto& v : hx) v = half_bits(value(v) * -.5f + .0625f); put(x, hx); }
                            if (pass == 1) { for (auto& v : inverse) v *= -.5f; put(iv, inverse); }
                            if (pass == 2) {
                                std::rotate(counts.begin(), counts.begin() + 1, counts.end());
                                h = make_map(counts);
                                need(h.slots == slots && h.tiles[0].size() == request[0].tiles && h.tiles[1].size() == request[1].tiles, "Changed graph geometry differs");
                                upload_maps();
                            }
                            blank(); ck(hipGraphLaunch(both, d.stream)); ck(hipStreamSynchronize(d.stream)); verify(true);
                        }
                    }
                }
                need(get(x, hx.size()) == hx && get(iv, inverse.size()) == inverse &&
                     get(bounds, h.bounds.size()) == h.bounds && get(rows, h.rows.size()) == h.rows,
                     "Borrowed inputs mutated");
                blank();
                for (unsigned bad = 0; bad < 8; ++bad) {
                    auto r = request[1]; auto v = binding[1];
                    if (bad == 0) r.m = M - 1;
                    if (bad == 1) r.k = 768;
                    if (bad == 2) r.tile_rows = 48;
                    if (bad == 3) r.tiles = 0;
                    if (bad == 4) r.packed = true;
                    if (bad == 5) v.inverse = nullptr;
                    if (bad == 6) v.output_half = nullptr;
                    if (bad == 7) v.output_half = b + G + 1;
                    need(!lie_qualify_q2_tile32(&r, &v, d.stream), "Invalid candidate admitted"); ++refusals;
                }
                ck(hipStreamSynchronize(d.stream));
                for (auto v : get(b, values)) need(v == 0x7f7f, "Refused entry wrote output");
                if (pattern == 0) {
                    for (unsigned bad = 0; bad < 3; ++bad) {
                        auto invalid = h.bounds;
                        if (bad == 0) invalid[1] = -1;
                        if (bad == 1) invalid[512] = INT32_MAX;
                        put(bounds, invalid);
                        ck(hipMemset(tiles[1], 0x7f, h.tiles[1].size() * sizeof(int32_t)));
                        ck(hipMemset(map_count, 0x7f, sizeof(uint32_t)));
                        need(lie_qualify_q2_tile32_map_gpu(bounds, tiles[1], map_count,
                            request[1].tiles + (bad == 2 ? 1u : 0u), d.stream), "Map negative launch refused");
                        ck(hipStreamSynchronize(d.stream));
                        need(get(map_count, 1)[0] == UINT32_MAX, "Invalid map lacked sticky failure");
                        for (auto v : get(tiles[1], h.tiles[1].size())) need(v == int32_t(0x7f7f7f7f), "Invalid map partially published");
                        std::printf("{\"map_negative\":%u,\"counter_before\":2139062143,\"counter_after\":%u,\"expected_tiles\":%u,\"bounds_witness\":[%d,%d,%d],\"tiles\":[",
                            bad, get(map_count, 1)[0], request[1].tiles + (bad == 2 ? 1u : 0u), invalid[0], invalid[1], invalid[512]);
                        const auto saved_map = get(tiles[1], h.tiles[1].size());
                        for (size_t i = 0; i < saved_map.size(); ++i) std::printf("%s%d", i ? "," : "", saved_map[i]);
                        std::puts("]}");
                        ++map_negative;
                    }
                }
                retirement_attempted = true;
                const bool g = graphs.close(), e = events.close(), device = d.close();
                all_closed = g && e && device && all_closed; need(all_closed, "Fixture retirement failed");
            } catch (...) {
                if (!retirement_attempted) {
                    const bool g = graphs.close(), e = events.close(), device = d.close();
                    all_closed = g && e && device && all_closed;
                }
                throw;
            }
        }
        need(get(dw, hw.size()) == hw, "Encoded weights mutated");
        witness.flush(); need(bool(witness), "Witness write failed");
        passed = cases == 48 && timings == 32 && graph_replays == 3 && refusals == 104 && map_negative == 3;
    } catch (const std::exception& error) { std::fprintf(stderr, "Q2 tile32 fixture: %s\n", error.what()); }
    all_closed = weights.close() && all_closed;
    const bool archive_closed = gzclose(out) == Z_OK;
    std::printf("{\"complete\":%s,\"cases\":%u,\"timing_pairs\":%u,\"graph_replays\":%u,\"refusals\":%u,\"map_negative_controls\":%u,\"closed\":%s,\"archive_closed\":%s,\"operator_performance_assessed\":true,\"model_performance_assessed\":false}\n",
        passed ? "true" : "false", cases, timings, graph_replays, refusals, map_negative,
        all_closed ? "true" : "false", archive_closed ? "true" : "false");
    return passed && all_closed && archive_closed ? 0 : 1;
}
