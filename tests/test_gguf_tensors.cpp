// SPDX-License-Identifier: MIT
// Synthetic GGUF descriptor oracle; no original weights or model execution.
#include "lie/gguf_tensor_store.h"
#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include <cassert>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>
using Bytes = std::vector<unsigned char>;
using Reader = gufo::core::GgufReader;
static unsigned allocation_call, fail_allocation, comparisons;
extern "C" void *__real_calloc(size_t, size_t);
extern "C" void *__wrap_calloc(size_t n, size_t w) {
  if (fail_allocation && ++allocation_call == fail_allocation)
    return nullptr;
  return __real_calloc(n, w);
}
static void put(Bytes &b, uint64_t n, unsigned width) {
  for (unsigned i = 0; i < width; ++i)
    b.push_back((unsigned char)(n >> (8 * i)));
}
static void text(Bytes &b, std::string_view name) {
  put(b, name.size(), 8);
  b.insert(b.end(), name.begin(), name.end());
}
struct Tensor {
  std::string name;
  std::vector<uint64_t> dimensions;
  uint32_t type;
  uint64_t offset;
};
static Bytes image(const std::vector<Tensor> &t, size_t payload,
                   unsigned version = 3, uint64_t alignment = 32) {
  Bytes b{'G', 'G', 'U', 'F'};
  put(b, version, 4);
  put(b, t.size(), 8);
  put(b, 1, 8);
  text(b, "general.alignment");
  put(b, 10, 4);
  put(b, alignment, 8);
  for (const auto &r : t) {
    text(b, r.name);
    put(b, r.dimensions.size(), 4);
    for (auto n : r.dimensions)
      put(b, n, 8);
    put(b, r.type, 4);
    put(b, r.offset, 8);
  }
  while (b.size() % alignment)
    b.push_back(0);
  for (size_t i = 0; i < payload; ++i)
    b.push_back((unsigned char)(i * 17 + 3));
  return b;
}
static void check(const Bytes &b, bool expected) {
  lie_error error{};
  lie_gguf_metadata_store *metadata = nullptr;
  lie_gguf_tensor_store *store = nullptr;
  lie_status status =
      lie_gguf_metadata_parse(b.data(), b.size(), &metadata, &error);
  if (status == LIE_OK)
    status = lie_gguf_tensor_store_parse(b.data(), b.size(),
                                         lie_gguf_metadata_info_get(metadata),
                                         &store, &error);
  std::string old_error;
  auto reader = Reader::OpenMemory(b.data(), b.size(), &old_error);
  if ((status == LIE_OK) != expected || bool(reader) != expected) {
    std::cerr << "case " << comparisons << " expected " << expected
              << " C17=" << status << " reader=" << bool(reader) << " errors "
              << error.message << " / " << old_error << '\n';
    std::abort();
  }
  if (expected) {
    assert(lie_gguf_tensor_store_count(store) == reader->GetTensorCount());
    size_t n = 0;
    const auto *records = lie_gguf_tensor_store_records(store, &n);
    size_t index = 0;
    for (const auto &t : reader->GetTensors()) {
      assert(index < n);
      const auto &r = records[index++];
      assert(std::string_view(r.name.data, r.name.bytes) == t.name &&
             r.rank == t.dimensions.size());
      for (size_t i = 0; i < r.rank; ++i)
        assert(r.dimensions[i] == t.dimensions[i]);
      assert(r.type == static_cast<uint32_t>(t.type) && r.offset == t.offset &&
             r.elements == t.ElementCount() && r.size_bytes == t.size_bytes &&
             r.data == t.data);
      const auto found = reader->FindTensor(t.name);
      assert(found && found->data == r.data &&
             found->ElementCount() == r.elements);
      assert(reader->HasTensor(t.name) &&
             lie_gguf_tensor_store_find(store, r.name.data, r.name.bytes) ==
                 &r);
    }
    assert(index == n && !reader->HasTensor("missing") &&
           !reader->FindTensor("missing"));
    assert(!lie_gguf_tensor_store_find(store, "missing", 7));
    // Exercise the actual selected move/close bindings with a populated store.
    Reader moved(std::move(*reader));
    assert(moved.GetTensorCount() == n && !reader->GetTensorCount());
    *reader = std::move(moved);
    assert(reader->GetTensorCount() == n && !moved.GetTensorCount());
  }
  lie_gguf_tensor_store_close(&store);
  lie_gguf_metadata_close(&metadata);
  assert(!store && !metadata);
  ++comparisons;
}
int main() {
  for (unsigned version : {2u, 3u})
    for (uint32_t type = 0; type <= 40; ++type) {
      const auto format = static_cast<gufo::core::GgmlType>(type);
      const auto block = gufo::quant::QuantizedBlockElements(format);
      const size_t first = block ? block : 1;
      for (unsigned rank = 1; rank <= 8; ++rank) {
        std::vector<uint64_t> dimensions(rank, 2);
        dimensions[0] = first;
        size_t elements = first;
        for (unsigned i = 1; i < rank; ++i)
          elements *= dimensions[i];
        const auto bytes = gufo::quant::EncodedSizeBytes(format, elements);
        check(image({{"tensor", dimensions, type, 0}}, bytes ? bytes : 32,
                    version),
              bytes != 0);
      }
      if (block) {
        check(image({{"tensor", {block - 1, block}, type, 0}}, 32, version),
              false);
      }
    }
  check(image({}, 0), true);
  check(image({{"tensor", {0}, 0, 0}}, 32), false);
  check(image({{"tensor", {UINT64_MAX, 2}, 0, 0}}, 32), false);
  check(image({{"tensor", {}, 0, 0}}, 32), false);
  check(image({{"tensor", std::vector<uint64_t>(9, 1), 0, 0}}, 32), false);
  check(image({{"tensor", {1}, 65536, 0}}, 32), false);
  check(image({{"tensor", {1}, 0, 1}}, 32), false);
  check(image({{"tensor", {1}, 0, UINT64_MAX}}, 32), false);
  check(image({{"tensor", {8}, 0, 0}}, 31), false);
  check(image({{"same", {1}, 0, 0}, {"same", {1}, 0, 32}}, 36), false);
  // The reference allows overlapping tensor extents; preserve that behavior.
  check(image({{"first", {1}, 0, 0}, {"second", {1}, 0, 0}}, 4), true);
  check(image({{std::string("a\0b", 3), {1}, 0, 0}, {"a", {1}, 0, 32}}, 36),
        true);
  check(image({{"", {1}, 0, 0}}, 4), false);
  check(image({{std::string(65535, 'k'), {1}, 0, 0}}, 4), true);
  check(image({{std::string(65536, 'k'), {1}, 0, 0}}, 4), false);
  for (uint64_t alignment : {UINT64_C(1), UINT64_C(16), UINT64_C(64)})
    check(image({{"tensor", {1}, 0, 0}}, 4, 3, alignment), true);
  auto b = image({{"tensor", {1, 2, 3}, 0, 0}}, 24);
  for (size_t n = 1; n < b.size(); ++n) {
    Bytes prefix(b.begin(), b.begin() + n);
    check(prefix, false);
  }
  lie_error error{};
  lie_gguf_metadata_store *metadata = nullptr;
  assert(lie_gguf_metadata_parse(b.data(), b.size(), &metadata, &error) ==
         LIE_OK);
  for (unsigned failure = 1; failure <= 3; ++failure) {
    lie_gguf_tensor_store *partial = nullptr;
    allocation_call = 0;
    fail_allocation = failure;
    assert(lie_gguf_tensor_store_parse(b.data(), b.size(),
                                       lie_gguf_metadata_info_get(metadata),
                                       &partial, &error) == LIE_RESOURCE_LIMIT);
    fail_allocation = 0;
    lie_gguf_tensor_store_close(&partial);
    assert(!partial);
  }
  lie_gguf_tensor_store *first = nullptr, *second = nullptr,
                        *combined = nullptr;
  assert(lie_gguf_tensor_store_parse(b.data(), b.size(),
                                     lie_gguf_metadata_info_get(metadata),
                                     &first, &error) == LIE_OK);
  Bytes other = image({{"other", {1, 2, 3}, 0, 0}}, 24);
  assert(lie_gguf_tensor_store_parse(other.data(), other.size(),
                                     lie_gguf_metadata_info_get(metadata),
                                     &second, &error) == LIE_OK);
  assert(lie_gguf_tensor_store_create(2, &combined, &error) == LIE_OK);
  assert(lie_gguf_tensor_store_append(combined, first, &error) == LIE_OK);
  assert(lie_gguf_tensor_store_append(combined, second, &error) == LIE_OK);
  assert(lie_gguf_tensor_store_count(combined) == 2);
  lie_gguf_tensor_store_close(&first);
  lie_gguf_tensor_store_close(&second);
  assert(lie_gguf_tensor_store_find(combined, "tensor", 6) &&
         lie_gguf_tensor_store_find(combined, "other", 5));
  lie_gguf_tensor_store *duplicate = nullptr;
  assert(lie_gguf_tensor_store_create(4, &duplicate, &error) == LIE_OK);
  assert(lie_gguf_tensor_store_append(duplicate, combined, &error) == LIE_OK);
  assert(lie_gguf_tensor_store_append(duplicate, combined, &error) ==
         LIE_INVALID);
  assert(!lie_gguf_tensor_store_find(duplicate, "tensor", 6));
  // Retiring partial/combined descriptors does not read the borrowed mappings.
  b.clear();
  b.shrink_to_fit();
  other.clear();
  other.shrink_to_fit();
  lie_gguf_tensor_store_close(&duplicate);
  lie_gguf_tensor_store_close(&combined);
  lie_gguf_metadata_close(&metadata);
  std::cout << "CPU tensor oracle: " << comparisons
            << " acceptance/geometry/view comparisons; 3 allocation failures; "
               "split append/duplicate retirement; no GPU or model inference\n";
}
