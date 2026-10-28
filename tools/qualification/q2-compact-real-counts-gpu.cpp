// SPDX-License-Identifier: MIT
// Retained real counts/maps; synthetic Q2 operands. No model inference.
#include "q2-probe-common.hpp"
#include "q2-compact-code-stage-probe.h"
#include "iq2-real-route-fixture.h"
#include "q2-compact-real-counts-data.h"
#include <array>
#include <iomanip>

namespace {
constexpr unsigned Banks = 48, Slots = 20480;
constexpr size_t Values = size_t(Slots + 13) * M + 2 * G + 1;
struct Bank {
  lie_iq2_real_fixture fixture{};
  unsigned char *weights = nullptr;
  int32_t *tiles = nullptr, *bounds = nullptr, *rows = nullptr;
  uint16_t *result[2]{};
  std::array<std::array<unsigned char, RowBytes>, 32> oracle{};
  std::vector<uint16_t> canonical;
};

std::vector<unsigned char> encoded_weights(unsigned ordinal) {
  uint32_t seed = 0x936512abU ^ (ordinal * 0x9e3779b9U);
  std::vector<unsigned char> out(size_t(Experts) * M * RowBytes + 2 * G, 0x5a);
  for (size_t row = 0; row < size_t(Experts) * M; ++row) {
    for (unsigned sb = 0; sb < 3; ++sb) {
      auto *p = out.data() + G + row * RowBytes + sb * 84;
      for (unsigned j = 0; j < 80; ++j) p[j] = static_cast<unsigned char>(word(seed));
      const uint16_t d = half_bits((row % 11 == 0 ? 0.f : (row & 1 ? -1.f : 1.f)) *
                                  float(row % 31 + 1) * .000317f);
      const uint16_t mn = half_bits(float((row + sb) % 23 + 1) * .000193f);
      std::memcpy(p + 80, &d, 2); std::memcpy(p + 82, &mn, 2);
    }
  }
  return out;
}
lie_qwen_routed_request request(const Bank &b) {
  return {LIE_QWEN_ROUTED_Q2_SCALED_HALF, 10, 48, b.fixture.route.down_tiles, M, K, false};
}
lie_qwen_routed_bindings binding(const Bank &b, const uint16_t *x,
                                const float *inverse, unsigned arm) {
  return {b.weights + G, nullptr, x, inverse, nullptr, b.tiles, b.bounds,
          b.rows, b.rows, nullptr, b.result[arm] + G};
}
void launch(const Bank &b, const uint16_t *x, const float *inverse,
            unsigned arm, hipStream_t stream) {
  const auto r = request(b); const auto v = binding(b, x, inverse, arm);
  need(arm ? lie_qualify_q2_compact_code_stage(&r, &v, stream) :
             lie_hip_qwen_routed(&r, &v, stream), "Q2 real-count route refused");
}
void graph_binding(Device &d, const std::vector<Bank> &banks,
                   const uint16_t *x, const float *inverse) {
  size_t nodes = 0, roots = 0;
  ck(hipGraphGetNodes(d.graph, nullptr, &nodes));
  ck(hipGraphGetRootNodes(d.graph, nullptr, &roots));
  need(nodes == 96 && roots == 1, "Q2 real-count graph extent differs");
  for (unsigned ordinal = 0; ordinal < Banks; ++ordinal) {
    const auto &b = banks[ordinal];
    std::printf("{\"graph_bank\":%u,\"weights\":%llu,\"input\":%llu,\"inverse\":%llu,\"tiles\":%llu,\"bounds\":%llu,\"rows\":%llu,\"native_output\":%llu,\"candidate_output\":%llu}\n",
      ordinal + 1, (unsigned long long)(uintptr_t)(b.weights + G),
      (unsigned long long)(uintptr_t)x, (unsigned long long)(uintptr_t)inverse,
      (unsigned long long)(uintptr_t)b.tiles, (unsigned long long)(uintptr_t)b.bounds,
      (unsigned long long)(uintptr_t)b.rows, (unsigned long long)(uintptr_t)(b.result[0] + G),
      (unsigned long long)(uintptr_t)(b.result[1] + G));
  }
  hipGraphNode_t current{}; ck(hipGraphGetRootNodes(d.graph, &current, &roots));
  void *functions[2]{};
  for (unsigned index = 0; index < 96; ++index) {
    const unsigned arm = index / Banks, ordinal = index % Banks;
    const auto r = request(banks[ordinal]); const auto b = binding(banks[ordinal], x, inverse, arm);
    lie_qwen_routed_plan plan{}; need(lie_qwen_routed_plan_make(&r, &plan), "Q2 graph plan refused");
    hipGraphNodeType type{}; ck(hipGraphNodeGetType(current, &type));
    need(type == hipGraphNodeTypeKernel, "Non-kernel Q2 graph node");
    hipKernelNodeParams p{}; ck(hipGraphKernelNodeGetParams(current, &p));
    const char *name = hipKernelNameRefByPtr(p.func, d.stream);
    need(name && std::strstr(name, arm ? "RoutedQ2CompactCodeStageKernel" : "RoutedQ2HalfStorageKernel"),
         "Wrong actual Q2 graph function");
    need(p.gridDim.x == plan.grid.x && p.gridDim.y == plan.grid.y && p.gridDim.z == 1 &&
         p.blockDim.x == 256 && p.blockDim.y == 1 && p.blockDim.z == 1 &&
         p.sharedMemBytes == 0 && p.kernelParams, "Q2 graph geometry differs");
    if (!functions[arm]) functions[arm] = p.func;
    need(functions[arm] == p.func && (!arm || functions[0] != p.func), "Q2 graph function alias");
    const std::array<uintptr_t, 12> expected{(uintptr_t)b.weights, (uintptr_t)b.input,
      (uintptr_t)b.tiles, (uintptr_t)b.bounds, (uintptr_t)b.rows_out, (uintptr_t)b.rows_out,
      0, (uintptr_t)b.output_half, 0, M, K, (uintptr_t)b.inverse};
    std::array<uintptr_t, 12> actual{};
    for (unsigned a = 0; a < 12; ++a) {
      need(p.kernelParams[a], "Missing Q2 graph argument storage");
      std::memcpy(&actual[a], p.kernelParams[a], sizeof(actual[a]));
      need(actual[a] == expected[a], "Borrowed Q2 graph argument differs");
    }
    std::printf("{\"graph_node\":%u,\"ordinal\":%u,\"arm\":%u,\"symbol\":\"%s\",\"grid\":[%u,%u,%u],\"block\":[256,1,1],\"dynamic_lds\":0,\"arguments\":[",
      index, ordinal + 1, arm, name, p.gridDim.x, p.gridDim.y, p.gridDim.z);
    for (unsigned a = 0; a < 12; ++a) std::printf("%s%llu", a ? "," : "", (unsigned long long)actual[a]);
    std::puts("]}");
    size_t next = 0; ck(hipGraphNodeGetDependentNodes(current, nullptr, &next));
    need(next == (index == 95 ? 0u : 1u), "Q2 graph dependency count differs");
    if (next) {
      hipGraphNode_t successor{}; ck(hipGraphNodeGetDependentNodes(current, &successor, &next));
      std::printf("{\"graph_edge\":%u,\"to\":%u}\n", index, index + 1); current = successor;
    }
  }
}
} // namespace

int main(int argc, char **argv) {
  if (argc == 2 && !std::strcmp(argv[1], "--build-info")) {
    std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"q2-compact-real-counts\",\"banks\":48,\"timing_repeats\":3,\"conditioning_passes\":2,\"performance_assessed\":false}");
    return 0;
  }
  if (argc != 3 || std::strcmp(argv[1], "--qualify")) return 2;
  const int fd = open(argv[2], O_CREAT | O_EXCL | O_WRONLY, 0600); if (fd < 0) return 2;
  gzFile out = gzdopen(fd, "wb1"); if (!out) { close(fd); return 2; }
  std::ofstream witness(std::string(argv[2]) + ".witness.jsonl"); witness << std::setprecision(17);
  Device d; bool passed = false; unsigned cases = 0, graphs = 0, timings = 0, refusals = 0;
  try {
    hipDeviceProp_t properties{}; ck(hipGetDeviceProperties(&properties, 0));
    need(!std::strncmp(properties.gcnArchName, "gfx1151", 7) && properties.warpSize == 32, "Wrong Q2 target");
    ck(hipStreamCreate(&d.stream)); std::vector<Bank> banks(Banks);
    std::vector<uint16_t> hx(size_t(Slots) * K); uint32_t seed = 0x58433321;
    for (auto &v : hx) v = half_bits(float(int(word(seed) % 257) - 128) / 64.f);
    const auto original_x = hx; auto *x = d.take<uint16_t>(hx.size()); put(x, hx);
    std::vector<float> inverse(Slots);
    for (unsigned s = 0; s < Slots; ++s) inverse[s] = (s % 7 == 0 ? -1.f : 1.f) *
      (s % 3 == 0 ? .5f : s % 3 == 1 ? 1.f : 2.f);
    auto *iv = d.take<float>(Slots); put(iv, inverse);
    const std::vector<uint16_t> poison(Values, 0x7f7f);
    for (unsigned i = 0; i < Banks; ++i) {
      auto &b = banks[i];
      need(lie_iq2_real_fixture_make(lie_q2_real_counts[i], i + 1, 0, &b.fixture), "C17 counts refused");
      need(b.fixture.route.down_tiles == lie_q2_real_down_tiles[i] &&
           !std::memcmp(b.fixture.map, lie_q2_real_down_maps[i], b.fixture.route.down_tiles * 4),
           "Actual retained Q2 down map differs");
      auto w = encoded_weights(i + 1); b.weights = d.take<unsigned char>(w.size()); put(b.weights, w);
      for (unsigned j = 0; j < 32; ++j) {
        const unsigned slot = (j * 9973u) % Slots, row = (j * 67u + 13) % M;
        std::memcpy(b.oracle[j].data(), w.data() + G +
          (size_t(b.fixture.expert_for_slot[slot]) * M + row) * RowBytes, RowBytes);
      }
      b.tiles = d.take<int32_t>(b.fixture.route.down_tiles);
      ck(hipMemcpy(b.tiles, b.fixture.map, b.fixture.route.down_tiles * 4, hipMemcpyHostToDevice));
      b.bounds = d.take<int32_t>(513); ck(hipMemcpy(b.bounds, b.fixture.bounds, 513 * 4, hipMemcpyHostToDevice));
      b.rows = d.take<int32_t>(b.fixture.padded_rows);
      ck(hipMemcpy(b.rows, b.fixture.rows_out, b.fixture.padded_rows * 4, hipMemcpyHostToDevice));
      for (auto &result : b.result) { result = d.take<uint16_t>(Values); put(result, poison); }
      std::printf("{\"route\":true,\"ordinal\":%u,\"down_tiles\":%u,\"padded_rows\":%zu,\"slots\":20480}\n",
        i + 1, b.fixture.route.down_tiles, b.fixture.padded_rows);
    }
    std::printf("{\"workload\":\"real48counts-synthetic-Q2-operands\",\"data_sha256\":\"%s\",\"distinct_weight_banks\":48,\"row_permutation\":\"synthetic-reverse-slots\",\"model_inference\":false}\n", lie_q2_real_data_sha256);
    auto full = [&](unsigned arm) { for (const auto &b : banks) launch(b, x, iv, arm, d.stream); ck(hipGetLastError()); };
    auto verify = [&](unsigned index, int reference, bool changed, bool zero) {
      auto &b = banks[index]; auto a = get(b.result[0], Values), c = get(b.result[1], Values);
      need(a == c, "Complete real-count Q2 output differs");
      if (reference >= 0) {
        need(a == b.canonical, "Timed Q2 output differs from full reference");
        const uint64_t header[5]{cases, Slots, 0, 0, uint64_t(reference)}; bytes(out, header, sizeof(header));
        std::printf("{\"case\":%u,\"ordinal\":%u,\"kind\":\"timed_reference\",\"reference\":%d,\"exact_bits\":true}\n", cases++, index + 1, reference);
        return;
      }
      if (changed) need(a != b.canonical, "Changed graph input was ignored");
      pair(out, cases, Slots, a, c); double peak = 0, err = 0, norm = 0, maxerr = 0;
      for (size_t q = 0; q < Values; ++q) {
        if (q < G || q >= G + size_t(Slots) * M) need(a[q] == 0x7f7f, "Q2 guard write");
        else {
          need(a[q] != 0x7f7f && std::isfinite(value(a[q])), "Q2 missing/nonfinite output");
          if (zero) need((a[q] & 0x7fff) == 0, "Q2 zero-input output differs");
          peak = std::max(peak, double(std::abs(value(a[q]))));
        }
      }
      for (unsigned j = 0; j < 32; ++j) {
        const unsigned slot = (j * 9973u) % Slots, row = (j * 67u + 13) % M;
        const auto *w = b.oracle[j].data(); const auto *in = hx.data() + size_t(slot) * K;
        double expected = 0; for (unsigned k = 0; k < K; ++k) expected += double(decode(w, k)) * double(value(in[k]));
        expected *= inverse[slot]; const uint16_t bits = a[G + size_t(slot) * M + row];
        const double error = double(value(bits)) - expected;
        err += error * error; norm += expected * expected; maxerr = std::max(maxerr, std::abs(error));
        witness << "{\"case\":" << cases << ",\"slot\":" << slot << ",\"row\":" << row << ",\"offset\":16,\"inverse\":" << inverse[slot] << ",\"output_bits\":" << bits << ",\"weights\":[";
        for (unsigned k = 0; k < RowBytes; ++k) witness << (k ? "," : "") << unsigned(w[k]);
        witness << "],\"input_bits\":["; for (unsigned k = 0; k < K; ++k) witness << (k ? "," : "") << in[k];
        witness << "]}\n";
      }
      const double rms = std::sqrt(err / std::max(norm, 1e-30)), relative = maxerr / std::max(peak, 1e-30);
      need(rms <= .002 && relative <= .002, "Q2 encoded FP64 rejected");
      std::printf("{\"case\":%u,\"ordinal\":%u,\"kind\":\"%s\",\"slots\":20480,\"offset\":16,\"values\":%zu,\"fp64_samples\":32,\"fp64_relative_rms\":%.12g,\"fp64_relative_peak\":%.12g,\"exact_bits\":true,\"guards\":true,\"required_stores\":true,\"zero_input\":%s}\n",
        cases++, index + 1, changed ? "changed_graph" : "numeric", Values, rms, relative, zero ? "true" : "false");
      if (!changed) b.canonical = std::move(a);
    };
    full(0); full(1); ck(hipStreamSynchronize(d.stream));
    for (unsigned i = 0; i < Banks; ++i) verify(i, -1, false, false);
    ck(hipStreamBeginCapture(d.stream, hipStreamCaptureModeGlobal)); full(0); full(1);
    ck(hipStreamEndCapture(d.stream, &d.graph)); graph_binding(d, banks, x, iv);
    ck(hipGraphInstantiate(&d.replay, d.graph, nullptr, nullptr, 0));
    const unsigned changed_ordinals[]{0, 23, 47};
    for (unsigned graph = 0; graph < 3; ++graph) {
      for (auto &v : hx) v = graph == 2 ? half_bits(0.f) : half_bits(float(int(word(seed) % 129) - 64) / 32.f);
      put(x, hx); for (auto &b : banks) for (auto *result : b.result) put(result, poison);
      ck(hipGraphLaunch(d.replay, d.stream)); ck(hipStreamSynchronize(d.stream));
      verify(changed_ordinals[graph], -1, true, graph == 2); ++graphs;
    }
    hx = original_x; put(x, hx);
    auto timed = [&](unsigned arm) {
      ck(hipStreamSynchronize(d.stream)); for (unsigned i = 0; i < 2; ++i) full(arm);
      ck(hipStreamSynchronize(d.stream)); const auto start = std::chrono::steady_clock::now();
      for (unsigned i = 0; i < 3; ++i) full(arm); ck(hipStreamSynchronize(d.stream));
      return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / 3;
    };
    for (unsigned sample = 0; sample < 8; ++sample) {
      for (auto &b : banks) for (auto *result : b.result) put(result, poison);
      double a = 0, c = 0; if (sample & 1) { c = timed(1); a = timed(0); } else { a = timed(0); c = timed(1); }
      const unsigned first = cases; for (unsigned i = 0; i < Banks; ++i) verify(i, int(i), false, false);
      std::printf("{\"timing\":true,\"sample\":%u,\"warmup\":%s,\"order\":\"%s\",\"native_ms\":%.12g,\"candidate_ms\":%.12g,\"repeats\":3,\"conditioning_passes\":2,\"route\":\"eager48-Q2-distinct-banks\",\"reference_first_case\":%u,\"verified_ordinals\":48}\n",
        sample, sample < 2 ? "true" : "false", sample & 1 ? "BA" : "AB", a, c, first); ++timings;
    }
    auto r = request(banks[0]); auto b = binding(banks[0], x, iv, 1);
    const auto saved = get(banks[0].result[1], Values);
    auto refuse = [&](const lie_qwen_routed_request *rp, const lie_qwen_routed_bindings *bp) {
      need(!lie_qualify_q2_compact_code_stage(rp, bp, d.stream), "Invalid Q2 binding admitted"); ++refusals;
    };
    refuse(nullptr, &b); refuse(&r, nullptr);
    for (unsigned i = 0; i < 7; ++i) {
      auto q = r; switch (i) { case 0: --q.m; break; case 1: q.k = 768; break;
        case 2: q.tile_rows = 16; break; case 3: q.packed = true; break;
        case 4: q.storage_type = 8; break; case 5: q.tiles = 0; break;
        default: q.operation = LIE_QWEN_ROUTED_Q2_SCALED; }
      refuse(&q, &b);
    }
    for (unsigned i = 0; i < 9; ++i) {
      auto v = b; switch (i) { case 0: v.weights = nullptr; break; case 1: v.input = nullptr; break;
        case 2: v.tiles = nullptr; break; case 3: v.bounds = nullptr; break; case 4: v.rows_in = nullptr; break;
        case 5: v.rows_out = nullptr; break; case 6: v.inverse = nullptr; break;
        case 7: v.output_half = nullptr; break; default: v.weights = nullptr; v.input = nullptr; }
      refuse(&r, &v);
    }
    ck(hipStreamSynchronize(d.stream)); need(get(banks[0].result[1], Values) == saved, "Refused call wrote output");
    std::printf("{\"device_binding_refusals\":%u,\"output_unchanged\":true}\n", refusals);
    for (unsigned i = 0; i < Banks; ++i) {
      const auto &bank = banks[i]; const auto weights = encoded_weights(i + 1);
      need(get(bank.weights, weights.size()) == weights, "Borrowed Q2 bank changed");
      need(get(bank.tiles, bank.fixture.route.down_tiles) == std::vector<int32_t>(bank.fixture.map,
        bank.fixture.map + bank.fixture.route.down_tiles), "Borrowed Q2 map changed");
      need(get(bank.bounds, 513) == std::vector<int32_t>(bank.fixture.bounds, bank.fixture.bounds + 513), "Borrowed Q2 bounds changed");
      need(get(bank.rows, bank.fixture.padded_rows) == std::vector<int32_t>(bank.fixture.rows_out,
        bank.fixture.rows_out + bank.fixture.padded_rows), "Borrowed Q2 rows changed");
    }
    need(get(x, hx.size()) == hx && get(iv, inverse.size()) == inverse, "Borrowed Q2 input changed");
    witness.flush(); need(bool(witness), "Q2 witness write failed");
    passed = cases == 435 && graphs == 3 && timings == 8 && refusals == 18;
  } catch (const std::exception &e) { std::fprintf(stderr, "Real-count Q2: %s\n", e.what()); }
  const bool closed = d.close(), archive = gzclose(out) == Z_OK;
  std::printf("{\"complete\":%s,\"cases\":%u,\"graph_replays\":%u,\"timings\":%u,\"refusals\":%u,\"closed\":%s,\"archive_closed\":%s,\"borrowed_synthetic_bytes_verified\":%s,\"model_inference\":false}\n",
    passed ? "true" : "false", cases, graphs, timings, refusals, closed ? "true" : "false",
    archive ? "true" : "false", passed ? "true" : "false");
  return passed && closed && archive ? 0 : 1;
}
