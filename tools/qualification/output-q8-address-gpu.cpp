// SPDX-License-Identifier: MIT
// Reuse the unchanged plain-output full-array, FP64 and archive helpers.
// The retained fixture main is compiled but never called by this client.
#define main lie_retained_plain_output_fixture_main
#include "plain-output-gpu.cpp"
#undef main
#include "output-q8-address-probe.h"
#include "output-q8-address-graph.h"
#include "output-q8-address-symbols.h"

constexpr std::array<unsigned, 6> AddressRows{1024, 1025, 1055, 2047, 2048, 2049};
struct AddressOwned: Device {
  std::vector<hipGraph_t> graphs;
  std::vector<hipGraphExec_t> execs;
  std::vector<hipEvent_t> events;
  bool close() {
    bool ok = hipDeviceSynchronize() == hipSuccess;
    for (auto event: events) if (hipEventDestroy(event) != hipSuccess) ok = false;
    for (auto exec: execs) if (hipGraphExecDestroy(exec) != hipSuccess) ok = false;
    for (auto graph: graphs) if (hipGraphDestroy(graph) != hipSuccess) ok = false;
    return Device::close() && ok;
  }
};
static void run_output(unsigned arm, const Weight *w, const uint16_t *x,
                       float *y, unsigned rows, hipStream_t stream) {
  const auto entry = arm ? lie_qualify_output_q8_buffer32 : lie_qualify_output_q8_native64;
  require(arm < 2 && entry(w, x, y, rows, M, K, stream), "Q8 output binding refused");
}

static void graph_check(hipGraph_t graph, hipStream_t stream,
                        const std::vector<lie_output_q8_graph_binding> &bindings, int timing_arm) {
  const size_t want = timing_arm < 0 ? 2 : 3;
  require(bindings.size() == want && timing_arm >= -1 && timing_arm <= 1, "Invalid graph scope");
  size_t count = 0;
  check(hipGraphGetNodes(graph, nullptr, &count)); require(count == want, "Graph node count differs");
  std::vector<hipGraphNode_t> nodes(count);
  check(hipGraphGetNodes(graph, nodes.data(), &count));
  const char *names[2] = {LIE_OUTPUT_NATIVE_SYMBOL, LIE_OUTPUT_BUFFER_SYMBOL};
  std::vector<unsigned> ids(count, 99);
  unsigned seen = 0;
  std::printf("{\"output_graph\":true,\"timing_arm\":%d,\"bindings\":[", timing_arm);
  for (size_t i = 0; i < count; ++i) {
    const auto &b = bindings[i]; require(lie_output_q8_graph_binding_valid(&b), "Invalid graph binding");
    std::printf("%s[%llu,%llu,%llu,%u]", i ? "," : "",
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(b.weights)),
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(b.input)),
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(b.output)), b.rows);
  }
  std::fputs("],\"nodes\":[", stdout);
  for (size_t i = 0; i < count; ++i) {
    hipGraphNodeType type{}; check(hipGraphNodeGetType(nodes[i], &type));
    require(type == hipGraphNodeTypeKernel, "Unexpected graph node type");
    hipKernelNodeParams p{}; check(hipGraphKernelNodeGetParams(nodes[i], &p));
    const char *name = hipKernelNameRefByPtr(p.func, stream); require(name, "Kernel name unavailable");
    const uint32_t grid[3] = {p.gridDim.x, p.gridDim.y, p.gridDim.z};
    const uint32_t block[3] = {p.blockDim.x, p.blockDim.y, p.blockDim.z};
    for (size_t j = 0; j < count; ++j) {
      const unsigned arm = timing_arm < 0 ? unsigned(j) : unsigned(timing_arm);
      if (!(seen & (1u << j)) && !std::strcmp(name, names[arm]) &&
          lie_output_q8_graph_node(&bindings[j], p.kernelParams, 12, grid, block, p.sharedMemBytes)) {
        ids[i] = unsigned(j); seen |= 1u << j; break;
      }
    }
    require(ids[i] != 99, "Actual graph function/arguments differ");
    std::printf("%s{\"id\":%u,\"name\":\"%s\",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"dynamic_lds\":%u,\"argument_hex\":[",
        i ? "," : "", ids[i], name, grid[0], grid[1], grid[2], block[0], block[1], block[2], p.sharedMemBytes);
    for (unsigned arg = 0; arg < 12; ++arg) {
      std::printf("%s\"", arg ? "," : "");
      const auto *raw = static_cast<const unsigned char *>(p.kernelParams[arg]);
      for (unsigned byte = 0; byte < (arg == 11 ? 72 : 8); ++byte) std::printf("%02x", raw[byte]);
      std::fputc('"', stdout);
    }
    std::fputs("]}", stdout);
  }
  require(seen == (1u << count) - 1, "Missing graph binding");
  size_t edges = 0; check(hipGraphGetEdges(graph, nullptr, nullptr, &edges));
  require(edges == count - 1, "Graph edge count differs");
  std::vector<hipGraphNode_t> from(edges), to(edges);
  check(hipGraphGetEdges(graph, from.data(), to.data(), &edges));
  unsigned found = 0;
  std::fputs("],\"edges\":[", stdout);
  for (size_t i = 0; i < edges; ++i) {
    const auto a = std::find(nodes.begin(), nodes.end(), from[i]);
    const auto b = std::find(nodes.begin(), nodes.end(), to[i]);
    require(a != nodes.end() && b != nodes.end(), "Unknown graph edge");
    const unsigned low = ids[a - nodes.begin()], high = ids[b - nodes.begin()];
    require(high == low + 1 && !(found & (1u << low)), "Wrong graph chain");
    found |= 1u << low;
    std::printf("%s[%u,%u]", i ? "," : "", low, high);
  }
  require(found == (1u << (count - 1)) - 1, "Missing graph edge");
  std::puts("]}");
}

int main(int argc, char **argv) {
  if (argc == 2 && !std::strcmp(argv[1], "--build-info")) {
    std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"plain-output-q8-buffer32\",\"m\":2560,\"k\":6144,\"performance_assessed\":false}");
    return 0;
  }
  if (argc != 3 || std::strcmp(argv[1], "--qualify")) return 2;
  const int fd = open(argv[2], O_CREAT | O_EXCL | O_WRONLY, 0600);
  if (fd < 0) return 2;
  gzFile archive = gzdopen(fd, "wb1"); if (!archive) { close(fd); return 2; }
  const std::string sample_path = std::string(argv[2]) + ".oracle.gz";
  const int sample_fd = open(sample_path.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0600);
  if (sample_fd < 0) { gzclose(archive); return 2; }
  gzFile samples = gzdopen(sample_fd, "wb1");
  if (!samples) { close(sample_fd); gzclose(archive); return 2; }
  AddressOwned own;
  unsigned records = 0, numerical = 0, graphs = 0, timed = 0;
  bool complete = false;
  try {
    hipDeviceProp_t properties{}; check(hipGetDeviceProperties(&properties, 0));
    require(!std::strncmp(properties.gcnArchName, "gfx1151", 7) && properties.warpSize == 32, "Unexpected target");
    check(hipStreamCreateWithFlags(&own.stream, hipStreamNonBlocking));
    const size_t w_count = size_t(M) * (K / 32) + G;
    auto *w_base = own.take<uint8_t>(w_count * sizeof(Weight) + 14);
    Weight *w = nullptr;
    std::array<uint16_t *, AddressRows.size()> xs{};
    std::array<float *, AddressRows.size()> as{}, bs{};
    for (size_t i = 0; i < AddressRows.size(); ++i) {
      xs[i] = own.take<uint16_t>(size_t(AddressRows[i]) * K + G);
      as[i] = own.take<float>(size_t(AddressRows[i]) * M + 2 * G);
      bs[i] = own.take<float>(size_t(AddressRows[i]) * M + 2 * G);
    }
    std::vector<Weight> hw(w_count);
    std::vector<uint16_t> hx;
    std::vector<float> blank;
    auto prepare = [&](unsigned pattern, unsigned index, unsigned phase, unsigned salt = 0) {
      w = reinterpret_cast<Weight *>(w_base + phase);
      uint32_t seed = 0x6cf19d2bu + pattern + salt * 317;
      const unsigned n = AddressRows[index];
      for (auto &b: hw) {
        const auto q = random_word(seed);
        b.d = uint16_t(((9 + q % 6) << 10) | (q & 1023) | ((q & 1) ? 0x8000 : 0));
        if (pattern == 1 && q % 7 == 0) b.d = 0;
        for (unsigned j = 0; j < 32; ++j)
          b.q[j] = pattern == 1 ? int8_t(j % 3 == 0 ? 127 : j % 3 == 1 ? -128 : 0) : int8_t(random_word(seed) & 255);
      }
      hx.resize(size_t(n) * K + G);
      for (auto &v: hx) {
        const auto q = random_word(seed);
        v = uint16_t(((9 + q % 5) << 10) | (q & 1023) | ((q & 1) ? 0x8000 : 0));
        if (pattern == 1 && q % 11 == 0) v = 0;
      }
      blank.assign(size_t(n) * M + 2 * G, std::bit_cast<float>(uint32_t(0x7fc12345)));
      put(w, hw); put(xs[index], hx);
    };
    auto verify = [&](unsigned index, unsigned phase, bool replay) {
      const unsigned n = AddressRows[index];
      const auto a = get(as[index], blank.size()), b = get(bs[index], blank.size());
      bool guards = true, finite = true;
      for (size_t i = 0; i < a.size(); ++i) {
        if (i < G || i >= G + size_t(n) * M)
          guards &= std::bit_cast<uint32_t>(a[i]) == 0x7fc12345u && std::bit_cast<uint32_t>(b[i]) == 0x7fc12345u;
        else finite &= std::isfinite(a[i]) && std::isfinite(b[i]);
      }
      double ma = 0, mb = 0;
      const auto bad_a = oracle(hw, hx, a, n, ma), bad_b = oracle(hw, hx, b, n, mb);
      archive_pair(archive, records, n, a, b);
      archive_samples(samples, records, n, hw, hx, a, b);
      const auto different = differences(a, b);
      auto corrupt = b; corrupt[G] = std::bit_cast<float>(std::bit_cast<uint32_t>(corrupt[G]) ^ 1u);
      const bool detector = differences(b, corrupt) == 1;
      const bool inputs = immutable(w, hw) && immutable(xs[index], hx);
      std::printf("{\"case\":%u,\"rows\":%u,\"phase\":%u,\"graph\":%s,\"mismatched_values\":%llu,\"finite\":%s,\"guards\":%s,\"inputs_unchanged\":%s,\"fp64_samples_per_arm\":16,\"fp64_max_abs\":%.9g,\"detector_verified\":%s}\n",
          records, n, phase, replay ? "true" : "false", static_cast<unsigned long long>(different), finite ? "true" : "false",
          guards ? "true" : "false", inputs ? "true" : "false", std::max(ma, mb), detector ? "true" : "false");
      ++records; ++numerical;
      require(!different && finite && guards && inputs && !bad_a && !bad_b && detector, "Complete numerical/FP64/immutable check failed");
    };
    for (unsigned phase: {0u, 2u, 14u})
      for (unsigned i = 0; i < AddressRows.size(); ++i)
        for (unsigned pattern = 0; pattern < 2; ++pattern) {
          prepare(pattern, i, phase); put(as[i], blank); put(bs[i], blank);
          run_output(0, w + G, xs[i] + G, as[i] + G, AddressRows[i], own.stream);
          run_output(1, w + G, xs[i] + G, bs[i] + G, AddressRows[i], own.stream);
          check(hipStreamSynchronize(own.stream)); verify(i, phase, false);
        }
    constexpr unsigned index = 4;
    static_assert(AddressRows[index] == 2048);
    prepare(0, index, 0);
    check(hipStreamBeginCapture(own.stream, hipStreamCaptureModeThreadLocal));
    run_output(0, w + G, xs[index] + G, as[index] + G, 2048, own.stream);
    run_output(1, w + G, xs[index] + G, bs[index] + G, 2048, own.stream);
    check(hipStreamEndCapture(own.stream, &own.graph));
    graph_check(own.graph, own.stream, {{w + G, xs[index] + G, as[index] + G, 2048},
                                      {w + G, xs[index] + G, bs[index] + G, 2048}}, -1);
    check(hipGraphInstantiate(&own.replay, own.graph, nullptr, nullptr, 0));
    for (unsigned replay = 0; replay < 3; ++replay) {
      for (size_t j = G; j < hx.size(); ++j) hx[j] = half_rn(float(int((j * 13 + replay * 31) % 257) - 128) / 128.f);
      put(xs[index], hx); put(as[index], blank); put(bs[index], blank);
      check(hipGraphLaunch(own.replay, own.stream)); check(hipStreamSynchronize(own.stream));
      verify(index, 0, true); ++graphs;
    }
    std::array<Weight *, 3> tw{}; std::array<uint16_t *, 3> tx{};
    std::array<float *, 3> ta{}, tb{};
    std::array<std::vector<Weight>, 3> sw;
    std::array<std::vector<uint16_t>, 3> sx;
    std::array<std::vector<float>, 3> references;
    for (unsigned bank = 0; bank < 3; ++bank) {
      prepare(0, index, 0, bank + 23); sw[bank] = hw; sx[bank] = hx;
      tw[bank] = own.take<Weight>(hw.size()); tx[bank] = own.take<uint16_t>(hx.size());
      ta[bank] = own.take<float>(blank.size()); tb[bank] = own.take<float>(blank.size());
      put(tw[bank], hw); put(tx[bank], hx); put(ta[bank], blank); put(tb[bank], blank);
      run_output(0, tw[bank] + G, tx[bank] + G, ta[bank] + G, 2048, own.stream);
      run_output(1, tw[bank] + G, tx[bank] + G, tb[bank] + G, 2048, own.stream);
      check(hipStreamSynchronize(own.stream)); references[bank] = get(ta[bank], blank.size());
      const auto candidate = get(tb[bank], blank.size());
      archive_pair(archive, records, 2048, references[bank], candidate);
      archive_samples(samples, records, 2048, hw, hx, references[bank], candidate);
      double maxa = 0, maxb = 0;
      require(!differences(references[bank], candidate) && !oracle(hw, hx, references[bank], 2048, maxa) &&
              !oracle(hw, hx, candidate, 2048, maxb), "Timing reference/FP64 mismatch");
      std::printf("{\"reference\":%u,\"bank\":%u,\"fp64_samples_per_arm\":16}\n", records, bank);
      ++records;
    }
    std::array<hipGraphExec_t, 2> chains{};
    for (unsigned arm = 0; arm < 2; ++arm) {
      hipGraph_t graph = nullptr;
      check(hipStreamBeginCapture(own.stream, hipStreamCaptureModeThreadLocal));
      for (unsigned bank = 0; bank < 3; ++bank)
        run_output(arm, tw[bank] + G, tx[bank] + G, (arm ? tb[bank] : ta[bank]) + G, 2048, own.stream);
      check(hipStreamEndCapture(own.stream, &graph)); own.graphs.push_back(graph);
      std::vector<lie_output_q8_graph_binding> bindings;
      for (unsigned bank = 0; bank < 3; ++bank)
        bindings.push_back({tw[bank] + G, tx[bank] + G, (arm ? tb[bank] : ta[bank]) + G, 2048});
      graph_check(graph, own.stream, bindings, int(arm));
      check(hipGraphInstantiate(&chains[arm], graph, nullptr, nullptr, 0)); own.execs.push_back(chains[arm]);
    }
    hipEvent_t begin = nullptr, end = nullptr;
    check(hipEventCreate(&begin)); check(hipEventCreate(&end)); own.events = {begin, end};
    for (unsigned round = 0; round < 14; ++round) {
      float times[2]{};
      for (unsigned order = 0; order < 2; ++order) {
        const unsigned arm = (round + order) % 2;
        for (unsigned condition = 0; condition < 8; ++condition) check(hipGraphLaunch(chains[0], own.stream));
        check(hipStreamSynchronize(own.stream));
        check(hipEventRecord(begin, own.stream));
        for (unsigned repeat = 0; repeat < 16; ++repeat) check(hipGraphLaunch(chains[arm], own.stream));
        check(hipEventRecord(end, own.stream)); check(hipEventSynchronize(end));
        check(hipEventElapsedTime(&times[arm], begin, end));
      }
      for (unsigned bank = 0; bank < 3; ++bank) {
        const auto a = get(ta[bank], blank.size()), b = get(tb[bank], blank.size());
        archive_pair(archive, records, 2048, a, b); ++records;
        require(!differences(a, references[bank]) && !differences(b, references[bank]), "Timed full array changed");
      }
      std::printf("{\"timing_round\":%u,\"warmup\":%s,\"first\":%u,\"calls\":48,\"conditioning_calls\":24,\"native_ms\":%.9g,\"candidate_ms\":%.9g}\n",
          round, round < 2 ? "true" : "false", round % 2, times[0], times[1]);
      ++timed;
    }
    for (unsigned bank = 0; bank < 3; ++bank)
      require(immutable(tw[bank], sw[bank]) && immutable(tx[bank], sx[bank]), "Timing source mutated");
    complete = numerical == 39 && graphs == 3 && timed == 14 && records == 84;
  } catch (const std::exception &e) { std::fprintf(stderr, "Q8 output qualification: %s\n", e.what()); }
  const bool closed = own.close(), archived = gzclose(archive) == Z_OK, oracle_closed = gzclose(samples) == Z_OK;
  std::printf("{\"complete\":%s,\"numerical_cases\":%u,\"records\":%u,\"graph_replays\":%u,\"timing_rounds\":%u,\"closed\":%s,\"archive_closed\":%s,\"oracle_closed\":%s,\"model_inference\":false}\n",
      complete ? "true" : "false", numerical, records, graphs, timed, closed ? "true" : "false", archived ? "true" : "false", oracle_closed ? "true" : "false");
  return complete && closed && archived && oracle_closed ? 0 : 1;
}
