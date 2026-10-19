/* SPDX-License-Identifier: MIT */
#include "src/models/qwen/vision/encoder.hpp"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#include <unistd.h>

namespace {
using Bytes = std::vector<std::uint8_t>;
void put(Bytes& bytes, std::uint64_t value, unsigned count) {
  for (unsigned i = 0; i < count; ++i)
    bytes.push_back(static_cast<std::uint8_t>(value >> (i * 8)));
}
void text(Bytes& bytes, const char* value) {
  const std::string word(value);
  put(bytes, word.size(), 8);
  bytes.insert(bytes.end(), word.begin(), word.end());
}
Bytes minimal_gguf() {
  Bytes bytes{'G', 'G', 'U', 'F'};
  put(bytes, 3, 4);  // version
  put(bytes, 1, 8);  // tensor count
  put(bytes, 1, 8);  // metadata count
  text(bytes, "general.architecture");
  put(bytes, 8, 4);  // GGUF string
  text(bytes, "clip");
  text(bytes, "probe");
  put(bytes, 1, 4);  // rank
  put(bytes, 4, 8);  // four elements
  put(bytes, 0, 4);  // F32
  put(bytes, 0, 8);  // offset in data section
  while (bytes.size() % 32) bytes.push_back(0);
  bytes.resize(bytes.size() + 4 * sizeof(float));
  return bytes;
}
}  // namespace

int main() {
  char pattern[] = "/tmp/lie-vision-retained-XXXXXX";
  const char* directory = mkdtemp(pattern);
  assert(directory);
  const auto sidecar = std::filesystem::path(directory) / "mmproj-BF16.gguf";
  const auto bytes = minimal_gguf();
  {
    std::ofstream output(sidecar, std::ios::binary);
    assert(output.good());
    output.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    assert(output.good());
  }
  using gufo::models::qwen::vision::Encoder;
  std::shared_ptr<Encoder> retained;
  std::string error;
  assert(!Encoder::LieOpen("unused.gguf", sidecar, 5120, &retained, &error));
  assert(retained &&
         error == "incompatible Qwen vision metadata: clip.vision.projection_dim");
  assert(retained->LieClose(&error));
  assert(!Encoder::LieOpen("unused.gguf", sidecar, 5120, &retained, &error));
  assert(error == "invalid retained vision encoder output");
  retained.reset();
  std::filesystem::remove(sidecar);
  {
    std::ofstream output(sidecar, std::ios::binary);
    output.write("GGUF", 4);
  }
  error.clear();
  assert(!Encoder::LieOpen("unused.gguf", sidecar, 5120, &retained, &error));
  assert(retained && !error.empty());
  assert(retained->LieClose(&error));
  retained.reset();
  std::filesystem::remove(sidecar);
  assert(Encoder::LieOpen(std::filesystem::path(directory) / "target.gguf", {},
                          5120, &retained, &error));
  assert(!retained);
  std::filesystem::remove(directory);
}
