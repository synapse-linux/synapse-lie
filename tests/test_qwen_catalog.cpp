// SPDX-License-Identifier: MIT
// Metadata-only original GGUF plan oracle; sparse files contain no real
// weights.
#include "lie/gguf.h"
#include "lie/qwen_gguf_catalog.h"
#include "src/models/qwen38_flash_next/weights.hpp"
#include <algorithm>
#include <bit>
#include <cassert>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
namespace q = gufo::models::qwen38_flash_next;
using gufo::core::GgmlType;
using Bytes = std::vector<unsigned char>;
static unsigned allocation_failure, allocation_calls;
extern "C" void *__real_calloc(size_t, size_t);
extern "C" void *__wrap_calloc(size_t count, size_t bytes) {
  if (allocation_failure && ++allocation_calls == allocation_failure)
    return nullptr;
  return __real_calloc(count, bytes);
}
static void put(Bytes &b, uint64_t n, unsigned width) {
  for (unsigned i = 0; i < width; ++i)
    b.push_back((unsigned char)(n >> (8 * i)));
}
static void text(Bytes &b, std::string_view s) {
  put(b, s.size(), 8);
  b.insert(b.end(), s.begin(), s.end());
}
struct Meta {
  std::string name;
  uint32_t type;
  Bytes value;
};
struct Metadata {
  std::vector<Meta> entries;
  void drop(std::string_view name) {
    std::erase_if(entries, [&](const Meta &m) { return m.name == name; });
  }
  void integer(std::string name, uint64_t n, uint32_t type = 4) {
    drop(name);
    Bytes b;
    put(b, n, type == 4 ? 4 : type == 7 ? 1 : 8);
    entries.push_back({std::move(name), type, std::move(b)});
  }
  void string(std::string name, std::string value) {
    drop(name);
    Bytes b;
    text(b, value);
    entries.push_back({std::move(name), 8, std::move(b)});
  }
  void number(std::string name, float n) {
    drop(name);
    Bytes b;
    put(b, std::bit_cast<uint32_t>(n), 4);
    entries.push_back({std::move(name), 6, std::move(b)});
  }
  void array(std::string name, std::vector<uint64_t> words,
             uint32_t type = 10) {
    drop(name);
    Bytes b;
    put(b, type, 4);
    put(b, words.size(), 8);
    for (auto v : words)
      put(b, v, type == 4 || type == 5 ? 4 : 8);
    entries.push_back({std::move(name), 9, std::move(b)});
  }
};
static Metadata metadata(bool mtp = false, bool ple = false,
                         bool padded = true) {
  Metadata m;
  m.string("general.architecture", "qwen4exp");
  const std::pair<const char *, uint32_t> numbers[] = {
      {"block_count", mtp ? 49u : 48u},
      {"nextn_predict_layers", mtp ? 1u : 0u},
      {"embedding_length", 2560},
      {"context_length", 262144},
      {"hyper_connection.count", 4},
      {"hyper_connection.low_rank", 320},
      {"full_attention_interval", 4},
      {"attention.head_count", 24},
      {"attention.head_count_kv", 2},
      {"attention.key_length", 256},
      {"attention.value_length", 256},
      {"rope.dimension_count", 64},
      {"attention.indexer.head_count", 4},
      {"attention.indexer.key_length", 128},
      {"attention.indexer.top_k", 2048},
      {"ssm.conv_kernel", 4},
      {"ssm.state_size", 128},
      {"ssm.group_count", 16},
      {"ssm.time_step_rank", 48},
      {"ssm.inner_size", 6144},
      {"expert_count", 512},
      {"expert_used_count", 10},
      {"expert_feed_forward_length", 640},
      {"expert_shared_feed_forward_length", 640}};
  for (auto [name, n] : numbers)
    m.integer(std::string("qwen4exp.") + name, n);
  m.number("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6F);
  m.number("qwen4exp.rope.freq_base", 10000000.0F);
  m.array("qwen4exp.rope.dimension_sections", {11, 11, 10, 0});
  std::vector<uint64_t> ratios(mtp ? 49 : 48, 0);
  for (size_t i = 3; i < 48; i += 4)
    ratios[i] = 4;
  m.array("qwen4exp.attention.compress_ratios", ratios);
  if (padded) {
    m.integer("ds4.qwen4.down.logical_input", 640);
    m.integer("ds4.qwen4.down.physical_input", 768);
    m.string("ds4.qwen4.ngram.source_repository", "Qwen/Qwen3.8-Flash-Next");
    m.string("ds4.qwen4.ngram.source_revision",
             "de4b8e4d43b917e7706784d8bb445c9af86a3540");
  }
  if (ple) {
    m.array("qwen4exp.ple.layers", {0});
    m.integer("qwen4exp.ple.ngram_size", 3);
    m.integer("qwen4exp.ple.heads_per_ngram", 8);
    m.integer("qwen4exp.ple.conv_kernel", 4);
    m.integer("qwen4exp.ple.eos_token_id", 3);
    m.integer("qwen4exp.embedding_length_per_layer_input", 160);
    m.array("qwen4exp.ple.layer_multipliers",
            {1, UINT64_C(0x8000000000000001), UINT64_MAX});
    std::vector<uint64_t> offsets(16), vocab(16, 17);
    for (unsigned i = 0; i < 16; ++i)
      offsets[i] = i * 17;
    m.array("qwen4exp.ple.head_offsets", offsets);
    m.array("qwen4exp.ple.head_vocab_sizes", vocab);
  }
  return m;
}
struct Row {
  std::string name;
  uint64_t cols, rows, experts;
  GgmlType type;
  uint64_t offset = 0, bytes = 0;
};
struct Recorder {
  using Config = q::Config;
  using HcMixer = q::HcMixer;
  using LayerWeights = q::LayerWeights;
  std::deque<Row> rows;
  bool f16 = false;
  q::TensorRef Get(const std::string &name, uint64_t cols, uint64_t n,
                   uint64_t count, std::initializer_list<GgmlType> types,
                   bool required = true) {
    (void)required;
    GgmlType type = *types.begin();
    for (auto candidate : types)
      if (candidate == GgmlType::kQ8_0)
        type = candidate;
    for (auto candidate : types)
      if (candidate == (f16 ? GgmlType::kF16 : GgmlType::kQ8_0))
        type = candidate;
    rows.push_back({name, cols, n, count, type});
    q::TensorRef out;
    out.data = (const void *)1;
    out.type = type;
    out.cols = cols;
    out.rows = n;
    out.experts = count;
    out.name = rows.back().name;
    return out;
  }
#include "recording-layer.inc"
};
static Bytes header(const Metadata &m, uint64_t tensors) {
  Bytes b{'G', 'G', 'U', 'F'};
  put(b, 3, 4);
  put(b, tensors, 8);
  put(b, m.entries.size(), 8);
  for (const auto &e : m.entries) {
    text(b, e.name);
    put(b, e.type, 4);
    b.insert(b.end(), e.value.begin(), e.value.end());
  }
  return b;
}
static Bytes memory(const Metadata &m) {
  auto b = header(m, 0);
  while (b.size() % 32)
    b.push_back(0);
  return b;
}
static unsigned config_cases;
static void config_case(const Metadata &m, bool trunk = true) {
  auto b = memory(m);
  lie_gguf_reader *source = nullptr;
  lie_error error{};
  assert(lie_gguf_reader_open_memory(b.data(), b.size(), &source, &error) ==
         LIE_OK);
  lie_qwen_gguf_config native;
  std::memset(&native, 0x5a, sizeof(native));
  auto untouched = native;
  auto status = lie_qwen_gguf_config_read(source, trunk, &native, &error);
  std::string why;
  auto reader = gufo::core::GgufReader::OpenMemory(b.data(), b.size(), &why);
  assert(reader);
  auto old = q::Config::FromGguf(*reader, trunk, &why);
  if (bool(old) != (status == LIE_OK)) {
    std::cerr << "Config case " << config_cases
              << " mismatch: " << error.message << " / " << why << '\n';
    std::abort();
  }
  if (old) {
#include "compare-config.inc"
  } else {
    assert(!std::memcmp(&native, &untouched, sizeof(native)));
    assert(why == error.message);
  }
  assert(lie_gguf_reader_close(&source, &error) == LIE_OK);
  ++config_cases;
}
struct Files {
  std::filesystem::path dir;
  Files() {
    char p[] = "/tmp/lie-catalog-XXXXXX";
    assert(mkdtemp(p));
    dir = p;
  }
  ~Files() { std::filesystem::remove_all(dir); }
  std::string write(const char *name, const Metadata &m, Recorder &r) {
    uint64_t payload = 0;
    for (auto &t : r.rows) {
      payload = (payload + 31) / 32 * 32;
      t.offset = payload;
      uint32_t block, width;
      assert(lie_gguf_type_geometry((uint32_t)t.type, &block, &width,
                                    nullptr) == LIE_OK &&
             t.cols % block == 0);
      t.bytes = t.cols / block * width * t.rows * t.experts;
      assert(t.bytes && payload <= INT64_MAX - t.bytes);
      payload += t.bytes;
    }
    auto b = header(m, r.rows.size());
    for (const auto &t : r.rows) {
      text(b, t.name);
      put(b, t.experts > 1 ? 3 : 2, 4);
      put(b, t.cols, 8);
      put(b, t.rows, 8);
      if (t.experts > 1)
        put(b, t.experts, 8);
      put(b, (uint32_t)t.type, 4);
      put(b, t.offset, 8);
    }
    while (b.size() % 32)
      b.push_back(0);
    auto path = (dir / name).string();
    int fd = open(path.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    assert(fd >= 0);
    size_t at = 0;
    while (at < b.size()) {
      auto n = ::write(fd, b.data() + at, b.size() - at);
      assert(n > 0);
      at += (size_t)n;
    }
    assert(!ftruncate(fd, (off_t)(b.size() + payload)));
    struct stat st{};
    assert(!fstat(fd, &st));
    assert((uint64_t)st.st_blocks * 512 < 1024 * 1024);
    assert(!close(fd));
    return path;
  }
};
static void compare_tensor(const lie_qwen_gguf_tensor &n,
                           const q::TensorRef &r) {
  assert(n.type == (uint32_t)r.type && n.cols == r.cols && n.rows == r.rows &&
         n.experts == r.experts && n.file_offset == r.file_offset &&
         n.shard == r.shard);
  assert((n.data == nullptr) == r.empty());
  assert(n.name.bytes == r.name.size());
  if (n.name.bytes)
    assert(!std::memcmp(n.name.data, r.name.data(), n.name.bytes));
  assert(lie_qwen_gguf_tensor_row_bytes(n.type, n.cols) == r.RowBytes());
}
static void compare_mixer(const lie_qwen_gguf_mixer &n, const q::HcMixer &r) {
  compare_tensor(n.norm, r.norm);
  compare_tensor(n.down, r.down);
  compare_tensor(n.up, r.up);
  compare_tensor(n.inject, r.inject);
}
static void compare_layer(const lie_qwen_gguf_layer &n,
                          const q::LayerWeights &r) {
  assert(n.linear == r.linear);
#include "compare-layer.inc"
}
static void bindings(Files &files, unsigned test, bool ple, bool padded,
                     bool f16, bool output) {
  auto m = metadata(false, ple, padded);
  auto cfgbytes = memory(m);
  std::string why;
  auto cfgreader = gufo::core::GgufReader::OpenMemory(cfgbytes.data(),
                                                      cfgbytes.size(), &why);
  auto cfg = q::Config::FromGguf(*cfgreader, true, &why);
  assert(cfg);
  cfg->vocab_size = 16;
  Recorder record;
  record.f16 = f16;
  record.Get("token_embd.weight", cfg->hidden_size, 16, 1,
             {GgmlType::kQ8_0, GgmlType::kF16});
  if (output)
    record.Get("output.weight", cfg->hidden_size, 16, 1,
               {GgmlType::kQ8_0, GgmlType::kF16});
  record.Mixer("output_hc", *cfg, false);
  if (ple)
    record.Get("per_layer_token_embd.weight", cfg->ple_head_dim,
               cfg->ple_rows + 17, 1, {GgmlType::kIQ4_NL, GgmlType::kBF16});
  for (uint32_t i = 0; i < cfg->num_layers; ++i)
    record.Layer(*cfg, i, cfg->IsLinearLayer(i), cfg->IsPleLayer(i), false);
  auto path = files.write(("trunk" + std::to_string(test) + ".gguf").c_str(), m,
                          record);
  lie_error error{};
  lie_gguf_reader *source = nullptr;
  assert(lie_gguf_reader_open(path.c_str(), &source, &error) == LIE_OK);
  lie_qwen_gguf_catalog *native = nullptr;
  assert(lie_qwen_gguf_catalog_bind(source, nullptr, &native, &error) ==
         LIE_OK);
  for (unsigned fault = 1; fault <= 2; ++fault) {
    lie_qwen_gguf_catalog *partial = nullptr;
    allocation_calls = 0;
    allocation_failure = fault;
    auto status = lie_qwen_gguf_catalog_bind(source, nullptr, &partial, &error);
    allocation_failure = 0;
    assert(status == LIE_RESOURCE_LIMIT && allocation_calls == fault);
    assert(!lie_qwen_gguf_catalog_info_get(partial));
    assert(!lie_qwen_gguf_catalog_layer(partial, 0));
    assert((partial != nullptr) == (fault == 2));
    lie_qwen_gguf_catalog_close(&partial);
    assert(!partial && lie_gguf_reader_tensors(source));
  }
  auto reader = gufo::core::GgufReader::OpenFile(path, &why);
  assert(reader);
  auto old = q::ModelWeights::Bind(*reader, &why);
  if (!old) {
    std::cerr << why << '\n';
    std::abort();
  }
  const auto &info = *lie_qwen_gguf_catalog_info_get(native);
  compare_tensor(info.token_embd, old->token_embd);
  compare_tensor(info.output, old->output);
  compare_tensor(info.ple_table, old->ple_table);
  compare_mixer(info.hc_head, old->hc_head);
  assert(info.layers == old->layers.size());
  size_t i = 0;
  for (const auto &layer : old->layers)
    compare_layer(*lie_qwen_gguf_catalog_layer(native, i++), layer);
  if (!output) {
    assert(info.output.data == info.token_embd.data &&
           old->output.data == old->token_embd.data);
  }
  // Invalid tensor bindings preserve the legacy rejection and diagnostic.
  for (unsigned invalid = 0; invalid < 3; ++invalid) {
    auto damaged = record;
    if (invalid == 0)
      damaged.rows.front().name = "missing_embedding.weight";
    else if (invalid == 1)
      damaged.rows.front().cols += 32;
    else
      damaged.rows.front().type = GgmlType::kQ4_0;
    auto badpath = files.write(
        ("invalid-" + std::to_string(test) + "-" +
         std::to_string(invalid) + ".gguf").c_str(), m, damaged);
    lie_gguf_reader *badroot = nullptr;
    assert(lie_gguf_reader_open(badpath.c_str(), &badroot, &error) == LIE_OK);
    lie_qwen_gguf_catalog *partial = nullptr;
    assert(lie_qwen_gguf_catalog_bind(badroot, nullptr, &partial, &error) ==
           LIE_INVALID);
    assert(partial && !lie_qwen_gguf_catalog_info_get(partial));
    assert(!lie_qwen_gguf_catalog_layer(partial, 0));
    auto badreader = gufo::core::GgufReader::OpenFile(badpath, &why);
    assert(badreader);
    assert(!q::ModelWeights::Bind(*badreader, &why));
    assert(why == error.message);
    assert(lie_gguf_reader_close(&badroot, &error) == LIE_OK);
    lie_qwen_gguf_catalog_close(&partial);
  }
  // Predictor binds against pre-growth trunk constants, as in the actual
  // loader.
  auto draftmeta = metadata(true, false, false);
  Recorder draft;
  draft.f16 = f16;
  draft.Layer(*cfg, cfg->num_layers, false, false, true);
  auto draftpath = files.write(
      ("draft" + std::to_string(test) + ".gguf").c_str(), draftmeta, draft);
  lie_gguf_reader *draftroot = nullptr;
  assert(lie_gguf_reader_open(draftpath.c_str(), &draftroot, &error) == LIE_OK);
  lie_qwen_gguf_catalog *predictor = nullptr;
  assert(lie_qwen_gguf_catalog_bind(draftroot, &info.config, &predictor,
                                    &error) == LIE_OK);
  auto draftreader = gufo::core::GgufReader::OpenFile(draftpath, &why);
  assert(draftreader);
  auto mtp = q::MtpWeights::Bind(*draftreader, old->config, &why);
  assert(mtp);
  compare_layer(*lie_qwen_gguf_catalog_layer(predictor, 0), mtp->block);
  auto changed = info.config;
  ++changed.context_length;
  lie_qwen_gguf_catalog *bad = nullptr;
  assert(lie_qwen_gguf_catalog_bind(draftroot, &changed, &bad, &error) ==
             LIE_INVALID &&
         bad);
  lie_qwen_gguf_catalog_close(&bad);
  lie_qwen_gguf_catalog_grow_context(native, info.config.context_length + 4096);
  assert(info.config.context_length == 266240);
  assert(!lie_qwen_gguf_catalog_layer(native, info.layers));
  // The private bridge must transfer the borrowed range with its owner.
  auto moved = std::move(*old);
  q::ModelWeights assigned;
  assigned = std::move(moved);
  assert(assigned.layers.size() == info.layers);
  compare_layer(*lie_qwen_gguf_catalog_layer(native, 0), assigned.layers[0]);
  compare_layer(*lie_qwen_gguf_catalog_layer(native, info.layers - 1),
                assigned.layers[info.layers - 1]);
  auto moved_mtp = std::move(*mtp);
  q::MtpWeights assigned_mtp;
  assigned_mtp = std::move(moved_mtp);
  compare_layer(*lie_qwen_gguf_catalog_layer(predictor, 0), assigned_mtp.block);
  // Catalogue destruction must not inspect retired mappings.
  lie_qwen_gguf_catalog_close(&predictor);
  assert(lie_gguf_reader_close(&draftroot, &error) == LIE_OK);
  assert(lie_gguf_reader_close(&source, &error) == LIE_OK);
  lie_qwen_gguf_catalog_close(&native);
}
int main() {
  auto base = metadata();
  config_case(base);
  config_case(metadata(true), false);
  config_case(metadata(false, true));
  for (const auto &e : base.entries) {
    auto m = base;
    m.drop(e.name);
    config_case(m);
    if (e.type == 4) {
      m = base;
      m.integer(e.name, 0);
      config_case(m);
      m = base;
      m.integer(e.name, UINT32_MAX);
      config_case(m);
      m = base;
      m.integer(e.name, 1, 7);
      config_case(m);
    }
  }
  for (float n : {0.0F, -1.0F, std::numeric_limits<float>::infinity(),
                  std::numeric_limits<float>::quiet_NaN()}) {
    auto m = base;
    m.number("qwen4exp.attention.layer_norm_rms_epsilon", n);
    config_case(m);
  }
  auto legacy = base;
  legacy.drop("qwen4exp.rope.dimension_sections");
  config_case(legacy);
  legacy.string("ds4.qwen4.ngram.source_revision", "wrong");
  config_case(legacy);
  for (auto values :
       {std::vector<uint64_t>{11, 11, 10, 1},
        std::vector<uint64_t>{11, 11, 9, 0}, std::vector<uint64_t>{},
        std::vector<uint64_t>{UINT64_MAX, 11, 10, 0}}) {
    auto m = base;
    m.array("qwen4exp.rope.dimension_sections", values);
    config_case(m);
  }
  for (uint32_t type : {4u, 5u, 10u, 11u}) {
    auto m = metadata(false, true);
    m.array("qwen4exp.ple.layer_multipliers", {1, 2, 3}, type);
    config_case(m);
  }
  auto negative = base;
  negative.array("qwen4exp.rope.dimension_sections", {UINT64_MAX, 11, 10, 0},
                 11);
  config_case(negative);
  Files files;
  bindings(files, 0, false, true, false, false);
  bindings(files, 1, true, true, true, true);
  bindings(files, 2, false, false, false, true);
  std::cout << "CPU Qwen config/catalogue oracle: " << config_cases
            << " config comparisons, 3 complete 48-layer sparse catalogues "
               "plus MTP; no original weights/GPU/model forward\n";
}
