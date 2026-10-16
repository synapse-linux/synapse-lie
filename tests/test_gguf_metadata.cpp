// SPDX-License-Identifier: MIT
// CPU metadata-only compatibility oracle against the retained selected reader.
#include "lie/gguf_metadata.h"
#include "src/core/gguf_reader.hpp"
#include <bit>
#include <cassert>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>
using gufo::core::GgufReader;
using Bytes = std::vector<unsigned char>;
static unsigned allocation_call, fail_allocation;
extern "C" void *__real_calloc(size_t, size_t);
extern "C" void *__wrap_calloc(size_t n, size_t w) {
  if (fail_allocation && ++allocation_call == fail_allocation)
    return nullptr;
  return __real_calloc(n, w);
}
static void put(Bytes &b, uint64_t n, unsigned w) {
  for (unsigned i = 0; i < w; ++i)
    b.push_back(static_cast<unsigned char>(n >> (8 * i)));
}
static void text(Bytes &b, std::string_view s) {
  put(b, s.size(), 8);
  b.insert(b.end(), s.begin(), s.end());
}
static Bytes header(unsigned version, uint64_t count) {
  Bytes b{'G', 'G', 'U', 'F'};
  put(b, version, 4);
  put(b, 0, 8);
  put(b, count, 8);
  return b;
}
static void pad(Bytes &b, uint64_t alignment = 32) {
  while (b.size() % alignment)
    b.push_back(0);
}
static void scalar(Bytes &b, unsigned type, uint64_t bits) {
  static const unsigned widths[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
  if (type == 8)
    text(b, std::string_view("value\0tail", 10));
  else
    put(b, bits, widths[type]);
}
static void entry(Bytes &b, std::string_view key, unsigned type,
                  uint64_t bits) {
  text(b, key);
  put(b, type, 4);
  scalar(b, type, bits);
}
static void same_double(double a, double b) {
  assert(std::bit_cast<uint64_t>(a) == std::bit_cast<uint64_t>(b));
}
static void compare(const lie_gguf_meta_value &v,
                    const gufo::core::GgufMetadataValue &r) {
#ifdef LIE_METADATA_CANDIDATE
  assert(v.type == r.type && v.kind == r.kind && v.count == r.count);
  switch (v.kind) {
  case LIE_GGUF_META_U64:
    assert(v.value.u64 == r.value.u64);
    break;
  case LIE_GGUF_META_I64:
    assert(v.value.i64 == r.value.i64);
    break;
  case LIE_GGUF_META_F64:
    same_double(v.value.f64, r.value.f64);
    break;
  case LIE_GGUF_META_BOOL:
    assert(v.value.boolean == r.value.boolean);
    break;
  case LIE_GGUF_META_STRING:
    assert(std::string_view(v.value.string, v.count) ==
           std::string_view(r.value.string, r.count));
    break;
  case LIE_GGUF_META_STRINGS:
    for (size_t i = 0; i < v.count; ++i)
      assert(
          std::string_view(v.value.strings[i].data, v.value.strings[i].bytes) ==
          std::string_view(r.value.strings[i].data, r.value.strings[i].bytes));
    break;
  case LIE_GGUF_META_U64S:
    for (size_t i = 0; i < v.count; ++i)
      assert(v.value.unsigned_array[i] == r.value.unsigned_array[i]);
    break;
  case LIE_GGUF_META_I64S:
    for (size_t i = 0; i < v.count; ++i)
      assert(v.value.signed_array[i] == r.value.signed_array[i]);
    break;
  case LIE_GGUF_META_F64S:
    for (size_t i = 0; i < v.count; ++i)
      same_double(v.value.float_array[i], r.value.float_array[i]);
    break;
  }
#else
  assert(v.type == static_cast<unsigned>(r.type));
  std::visit(
      [&](const auto &x) {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T, uint64_t>) {
          assert(v.kind == LIE_GGUF_META_U64 && v.value.u64 == x);
        } else if constexpr (std::is_same_v<T, int64_t>) {
          assert(v.kind == LIE_GGUF_META_I64 && v.value.i64 == x);
        } else if constexpr (std::is_same_v<T, double>) {
          assert(v.kind == LIE_GGUF_META_F64);
          same_double(v.value.f64, x);
        } else if constexpr (std::is_same_v<T, bool>) {
          assert(v.kind == LIE_GGUF_META_BOOL && v.value.boolean == x);
        } else if constexpr (std::is_same_v<T, std::string_view>) {
          assert(v.kind == LIE_GGUF_META_STRING &&
                 std::string_view(v.value.string, v.count) == x);
        } else {
          assert(v.count == x.size());
          if constexpr (std::is_same_v<T, std::vector<uint64_t>>) {
            assert(v.kind == LIE_GGUF_META_U64S);
            for (size_t i = 0; i < x.size(); ++i)
              assert(v.value.unsigned_array[i] == x[i]);
          } else if constexpr (std::is_same_v<T, std::vector<int64_t>>) {
            assert(v.kind == LIE_GGUF_META_I64S);
            for (size_t i = 0; i < x.size(); ++i)
              assert(v.value.signed_array[i] == x[i]);
          } else if constexpr (std::is_same_v<T, std::vector<double>>) {
            assert(v.kind == LIE_GGUF_META_F64S);
            for (size_t i = 0; i < x.size(); ++i)
              same_double(v.value.float_array[i], x[i]);
          } else {
            assert(v.kind == LIE_GGUF_META_STRINGS);
            for (size_t i = 0; i < x.size(); ++i)
              assert(std::string_view(v.value.strings[i].data,
                                      v.value.strings[i].bytes) == x[i]);
          }
        }
      },
      r.value);
#endif
}
static unsigned comparisons;
static void check(Bytes b, const std::vector<std::string> &keys,
                  bool expected) {
  lie_error error{};
  lie_gguf_metadata_store *store = nullptr;
  const bool accepted =
      lie_gguf_metadata_parse(b.data(), b.size(), &store, &error) == LIE_OK;
  std::string old_error;
  auto old = GgufReader::OpenMemory(b.data(), b.size(), &old_error);
  assert(accepted == expected && bool(old) == expected);
  if (accepted) {
    auto *info = lie_gguf_metadata_info_get(store);
    assert(info && info->version == old->GetVersion() &&
           info->alignment == old->GetAlignment());
    assert(lie_gguf_metadata_size(store) == old->GetMetadataCount());
    for (const auto &key : keys) {
      auto *v = lie_gguf_metadata_store_find(store, key.data(), key.size());
      auto *r = old->FindMetadata(key);
      assert(v && r);
      compare(*v, *r);
      const auto unsigned_value =
          v->kind == LIE_GGUF_META_U64 ? std::optional<uint64_t>(v->value.u64)
          : v->kind == LIE_GGUF_META_I64 && v->value.i64 >= 0
              ? std::optional<uint64_t>(static_cast<uint64_t>(v->value.i64))
              : std::nullopt;
      assert(old->GetMetadataUint64(key) == unsigned_value);
      const auto narrow_value =
          unsigned_value && *unsigned_value <= UINT32_MAX
              ? std::optional<uint32_t>(static_cast<uint32_t>(*unsigned_value))
              : std::nullopt;
      assert(old->GetMetadataUint32(key) == narrow_value);
      assert(bool(old->GetMetadataBool(key)) ==
             (v->kind == LIE_GGUF_META_BOOL));
      if (v->kind == LIE_GGUF_META_BOOL)
        assert(*old->GetMetadataBool(key) == bool(v->value.boolean));
      assert(bool(old->GetMetadataFloat32(key)) ==
             (v->kind == LIE_GGUF_META_F64));
      if (v->kind == LIE_GGUF_META_F64)
        assert(std::bit_cast<uint32_t>(*old->GetMetadataFloat32(key)) ==
               std::bit_cast<uint32_t>(static_cast<float>(v->value.f64)));
      assert(bool(old->GetMetadataString(key)) ==
             (v->kind == LIE_GGUF_META_STRING));
      if (v->kind == LIE_GGUF_META_STRING)
        assert(*old->GetMetadataString(key) ==
               std::string_view(v->value.string, v->count));
      const auto strings = old->GetMetadataStringArray(key);
      assert(strings.size() ==
             (v->kind == LIE_GGUF_META_STRINGS ? v->count : 0));
      for (size_t i = 0; i < strings.size(); ++i)
        assert(strings[i] == std::string_view(v->value.strings[i].data,
                                              v->value.strings[i].bytes));
#ifdef LIE_METADATA_CANDIDATE
      assert(bool(old->GetMetadataUnsignedArray(key)) ==
             (v->kind == LIE_GGUF_META_U64S));
      assert(bool(old->GetMetadataSignedArray(key)) ==
             (v->kind == LIE_GGUF_META_I64S));
      assert(bool(old->GetMetadataFloatArray(key)) ==
             (v->kind == LIE_GGUF_META_F64S));
#endif
    }
    assert(!lie_gguf_metadata_store_find(store, "missing", 7));
  }
  lie_gguf_metadata_close(&store);
  assert(!store);
  ++comparisons;
}
int main() {
#ifndef LIE_METADATA_CANDIDATE
  static_assert(sizeof(gufo::core::GgufMetadataValue) == 40);
#endif
  static_assert(sizeof(gufo::core::GgufTensorInfo) == 72);
  static_assert(sizeof(std::string_view) == 16);
  for (unsigned version : {2u, 3u}) {
    for (unsigned type = 0; type <= 12; ++type) {
      if (type == 9)
        continue;
      for (uint64_t bits :
           {UINT64_C(0), UINT64_C(1), UINT64_C(0xffffffffffffffff),
            UINT64_C(0x8000000080000000), UINT64_C(0x7ff800007fc00000)}) {
        Bytes b = header(version, 1);
        entry(b, "key", type, bits);
        pad(b);
        const bool valid = type != 7 || (bits & 255) <= 1;
        check(b, {"key"}, valid);
      }
    }
    for (unsigned type = 0; type <= 12; ++type) {
      if (type == 9)
        continue;
      for (unsigned count : {0u, 1u, 3u}) {
        Bytes b = header(version, 1);
        text(b, "array");
        put(b, 9, 4);
        put(b, type, 4);
        put(b, count, 8);
        for (unsigned i = 0; i < count; ++i)
          scalar(b, type, type == 7 ? i % 2 : UINT64_MAX - i);
        const size_t end = b.size();
        pad(b);
        check(b, {"array"}, true);
        if (count)
          for (size_t n = 24; n < end; ++n) {
            Bytes truncated(b.begin(), b.begin() + n);
            check(truncated, {}, false);
          }
      }
    }
  }
  for (uint64_t alignment :
       {UINT64_C(0), UINT64_C(1), UINT64_C(32), UINT64_C(64), UINT64_C(3),
        UINT64_C(0x100000000)}) {
    Bytes b = header(3, 1);
    entry(b, "general.alignment", 10, alignment);
    pad(b, 64);
    check(b, {"general.alignment"},
          alignment && !(alignment & (alignment - 1)) &&
              alignment <= UINT32_MAX);
  }
  {
    Bytes b = header(3, 2);
    entry(b, "same", 4, 1);
    entry(b, "same", 4, 2);
    pad(b);
    check(b, {}, false);
  }
  {
    Bytes b = header(3, 2);
    std::string key("a\0b", 3);
    entry(b, key, 4, 1);
    entry(b, "a", 4, 2);
    pad(b);
    check(b, {key, "a"}, true);
  }
  {
    Bytes b = header(3, 1);
    entry(b, "", 4, 1);
    pad(b);
    check(b, {}, false);
  }
  {
    Bytes b = header(3, 1);
    entry(b, "general.alignment", 5, 32);
    pad(b);
    check(b, {}, false);
  }
  {
    Bytes b = header(4, 0);
    pad(b);
    check(b, {}, false);
  }
  {
    Bytes b = header(3, UINT64_MAX);
    pad(b);
    check(b, {}, false);
  }
  {
    Bytes b = header(3, 1);
    text(b, "nested");
    put(b, 9, 4);
    put(b, 9, 4);
    put(b, 0, 8);
    pad(b);
    check(b, {}, false);
  }
  {
    Bytes b = header(3, 1);
    text(b, "array");
    put(b, 9, 4);
    put(b, 10, 4);
    put(b, UINT64_MAX, 8);
    pad(b);
    check(b, {}, false);
  }
  // Partial arrays own their allocation before failure; close needs no source
  // bytes.
  Bytes source = header(3, 1);
  text(source, "array");
  put(source, 9, 4);
  put(source, 8, 4);
  put(source, 2, 8);
  text(source, "first");
  text(source, "second");
  pad(source);
  for (unsigned failure = 1; failure <= 4; ++failure) {
    lie_error error{};
    lie_gguf_metadata_store *store = nullptr;
    allocation_call = 0;
    fail_allocation = failure;
    assert(lie_gguf_metadata_parse(source.data(), source.size(), &store,
                                   &error) == LIE_RESOURCE_LIMIT);
    fail_allocation = 0;
    lie_gguf_metadata_close(&store);
    assert(!store);
  }
  lie_gguf_metadata_store *store = nullptr;
  lie_error error{};
  assert(lie_gguf_metadata_parse(source.data(), source.size(), &store,
                                 &error) == LIE_OK);
  source.clear();
  source.shrink_to_fit();
  lie_gguf_metadata_close(&store);
  assert(!store);
  std::cout << "CPU metadata oracle: " << comparisons
            << " acceptance/value comparisons; 4 allocation failures; no GPU "
               "or model inference\n";
}
