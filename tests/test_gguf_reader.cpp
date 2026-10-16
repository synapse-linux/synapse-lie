// SPDX-License-Identifier: MIT
// Synthetic files, actual owned allocation/fd/map faults; no GPU/model forward.
#include "lie/gguf_reader.h"
#include "lie/gguf_split_path.h"
#include "src/core/gguf_reader.hpp"
#include <cassert>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <regex>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
using Reader = gufo::core::GgufReader;
using Bytes = std::vector<unsigned char>;
struct Allocation {
  void *pointer;
  size_t bytes;
};
static Allocation allocations[4096];
static bool tracking;
static unsigned attempts, fail_allocation, live_maps, map_calls, unmap_calls,
    fail_map, fail_unmap, fail_close;
static size_t live_bytes;
static lie_gguf_reader **reentrant;
extern "C" void *__real_malloc(size_t);
extern "C" void *__real_calloc(size_t, size_t);
extern "C" void __real_free(void *);
static bool allocation_fault() {
  return tracking && ++attempts == fail_allocation;
}
static void track(void *p, size_t bytes) {
  if (!tracking || !p)
    return;
  for (auto &a : allocations)
    if (!a.pointer) {
      a = {p, bytes};
      live_bytes += bytes;
      return;
    }
  std::abort();
}
extern "C" void *__wrap_malloc(size_t n) {
  if (allocation_fault())
    return nullptr;
  void *p = __real_malloc(n);
  track(p, n);
  return p;
}
extern "C" void *__wrap_calloc(size_t n, size_t w) {
  if (allocation_fault())
    return nullptr;
  void *p = __real_calloc(n, w);
  track(p, n * w);
  return p;
}
extern "C" void __wrap_free(void *p) {
  if (p)
    for (auto &a : allocations)
      if (a.pointer == p) {
        live_bytes -= a.bytes;
        a = {};
        break;
      }
  __real_free(p);
}
extern "C" void *__real_mmap(void *, size_t, int, int, int, off_t);
extern "C" int __real_munmap(void *, size_t);
extern "C" int __real_close(int);
extern "C" void *__wrap_mmap(void *p, size_t n, int prot, int flags, int fd,
                             off_t offset) {
  if (fail_map && !--fail_map) {
    errno = ENOMEM;
    return MAP_FAILED;
  }
  // The root is already published and busy before entering an OS acquisition.
  if (reentrant) {
    auto **slot = reentrant;
    reentrant = nullptr;
    auto *before = *slot;
    lie_error error{};
    assert(before && lie_gguf_reader_close(slot, &error) == LIE_INVALID &&
           *slot == before);
  }
  void *mapped = __real_mmap(p, n, prot, flags, fd, offset);
  if (mapped != MAP_FAILED) {
    ++live_maps;
    ++map_calls;
  }
  return mapped;
}
extern "C" int __wrap_munmap(void *p, size_t n) {
  if (reentrant) {
    auto **slot = reentrant;
    reentrant = nullptr;
    auto *before = *slot;
    lie_error error{};
    assert(lie_gguf_reader_close(slot, &error) == LIE_INVALID &&
           *slot == before);
  }
  if (fail_unmap && !--fail_unmap) {
    errno = EIO;
    return -1;
  }
  int rc = __real_munmap(p, n);
  if (!rc) {
    assert(live_maps);
    --live_maps;
    ++unmap_calls;
  }
  return rc;
}
extern "C" int __wrap_close(int fd) {
  int rc = __real_close(fd);
  if (fail_close && !--fail_close) {
    assert(!rc);
    errno = EIO;
    return -1;
  }
  return rc;
}
static void put(Bytes &b, uint64_t n, unsigned width) {
  for (unsigned i = 0; i < width; ++i)
    b.push_back((unsigned char)(n >> (8 * i)));
}
static void text(Bytes &b, std::string_view s) {
  put(b, s.size(), 8);
  b.insert(b.end(), s.begin(), s.end());
}
static void integer(Bytes &b, const char *key, uint64_t n, unsigned type = 10) {
  text(b, key);
  put(b, type, 4);
  put(b, n, type == 4 ? 4 : type == 7 ? 1 : 8);
}
static Bytes image(unsigned number, unsigned shards, uint64_t total = 2,
                   std::string architecture = "qwen", bool has_arch = true,
                   const char *tensor = "", unsigned version = 3,
                   unsigned count_type = 4) {
  Bytes b{'G', 'G', 'U', 'F'};
  put(b, version, 4);
  put(b, 1, 8);
  put(b, (shards != 1 ? 3 : 0) + (has_arch ? 1 : 0), 8);
  if (shards != 1) {
    integer(b, "split.count", shards, count_type);
    integer(b, "split.no", number);
    integer(b, "split.tensors.count", total);
  }
  if (has_arch) {
    text(b, "general.architecture");
    put(b, 8, 4);
    text(b, architecture);
  }
  text(b, *tensor ? tensor : "tensor_" + std::to_string(number));
  put(b, 1, 4);
  put(b, 4, 8);
  put(b, 0, 4);
  put(b, 0, 8);
  while (b.size() % 32)
    b.push_back(0);
  float values[]{1, 2, 3, 4};
  auto *p = (const unsigned char *)values;
  b.insert(b.end(), p, p + sizeof(values));
  return b;
}
struct Files {
  std::filesystem::path dir;
  Files() {
    char path[] = "/tmp/lie-reader-XXXXXX";
    assert(mkdtemp(path));
    dir = path;
  }
  std::string write(const std::string &name, const Bytes &bytes) {
    auto path = (dir / name).string();
    int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    assert(fd >= 0);
    size_t at = 0;
    while (at < bytes.size()) {
      auto n = ::write(fd, bytes.data() + at, bytes.size() - at);
      assert(n > 0);
      at += (size_t)n;
    }
    assert(!close(fd));
    return path;
  }
  ~Files() { std::filesystem::remove_all(dir); }
};
static unsigned file_cases, path_cases;
static void check_file(const std::string &path, bool expected, unsigned count) {
  lie_error error{};
  lie_gguf_reader *root = nullptr;
  bool accepted = lie_gguf_reader_open(path.c_str(), &root, &error) == LIE_OK;
  std::shared_ptr<Reader> reader;
  std::string why;
  bool reference = Reader::LieOpenFile(path, &reader, &why);
  if (accepted != expected || reference != expected) {
    std::cerr << path << " expected " << expected << " C17=" << accepted
              << " reader=" << reference << " errors " << error.message << " / "
              << why << '\n';
    std::abort();
  }
  if (expected) {
    const auto *info = lie_gguf_reader_info_get(root);
    assert(info && info->version == reader->GetVersion() &&
           info->alignment == reader->GetAlignment() &&
           info->size == reader->GetSize());
    assert((info->data == nullptr) == (reader->GetData() == nullptr));
    size_t n = 0;
    const auto *regions = lie_gguf_reader_regions(root, &n);
    assert(n == count && n == reader->GetMappedRegions().size());
    for (size_t i = 0; i < n; ++i) {
      assert(regions[i].size == reader->GetMappedRegions()[i].size &&
             regions[i].file_descriptor >= 0);
      assert(fcntl(regions[i].file_descriptor, F_GETFD) >= 0);
    }
    assert(lie_gguf_tensor_store_count(lie_gguf_reader_tensors(root)) ==
           reader->GetTensorCount());
    for (const auto &t : reader->GetTensors()) {
      auto *r = lie_gguf_tensor_store_find(lie_gguf_reader_tensors(root),
                                           t.name.data(), t.name.size());
      assert(r && r->size_bytes == t.size_bytes &&
             !std::memcmp(r->data, t.data, t.size_bytes));
    }
  }
  assert(lie_gguf_reader_close(&root, &error) == LIE_OK && !root);
  assert(reader && reader->LieClose(&why));
  reader.reset();
  assert(!live_maps);
  ++file_cases;
}
static void names() {
  const std::regex regex(R"(^(.*)-([0-9]+)-of-([0-9]+)\.gguf$)");
  std::vector<std::string> inputs = {
      "m-00001-of-00002.gguf", "-1-of-2.gguf",        "a-7-of-1.gguf",
      "a--01-of-0002.gguf",    "x-of-1-2-of-03.gguf", "a-1-of-2.GGUF",
      "a-1-of-.gguf",          "a--of-2.gguf",        "a-1-of-2.gguf.extra",
      "a-1-of-2.gguf\n",       "a-1-of-2.gguf\r",     "dir///a-01-of-02.gguf",
      "/a-1-of-2.gguf",        "./a-1-of-2.gguf",     "../a-1-of-2.gguf",
      "//a-1-of-2.gguf"};
  for (unsigned c = 1; c < 256; ++c)
    if (c != '/')
      inputs.push_back(std::string(1, (char)c) + "-01-of-02.gguf");
  for (const auto &path : inputs) {
    auto file = std::filesystem::path(path).filename().string();
    std::smatch m;
    bool old = std::regex_match(file, m, regex);
    lie_gguf_split_name name{};
    lie_error error{};
    bool accepted =
        lie_gguf_split_path_parse(path.c_str(), &name, &error) == LIE_OK;
    if (old != accepted) {
      std::cerr << "Filename grammar mismatch at case " << path_cases << '\n';
      std::abort();
    }
    if (old) {
      assert(name.index_width == static_cast<size_t>(m[2].length()) &&
             name.count_width == static_cast<size_t>(m[3].length()) &&
             name.prefix_bytes == static_cast<size_t>(m[1].length()));
      for (uint32_t count : {2u, 10u, 65535u})
        for (uint32_t index : {0u, count - 1}) {
          std::ostringstream part;
          part << m[1].str() << '-' << std::setfill('0')
               << std::setw((int)m[2].length()) << (index + 1) << "-of-"
               << std::setw((int)m[3].length()) << count << ".gguf";
          auto expected =
              (std::filesystem::path(path).parent_path() / part.str()).string();
          char *actual = nullptr;
          assert(lie_gguf_split_path_format(path.c_str(), &name, index, count,
                                            &actual, &error) == LIE_OK);
          // Redundant POSIX separators can differ lexically; their native file
          // path must have the same components without resolving symlinks or
          // parent '..'.
          assert(std::filesystem::path(actual) ==
                 std::filesystem::path(expected));
          free(actual);
        }
    }
    ++path_cases;
  }
}
static void faults(const std::string &path) {
  lie_error error{};
  lie_gguf_reader *r = nullptr;
  assert(!live_bytes && !live_maps);
  tracking = true;
  attempts = 0;
  reentrant = &r;
  assert(lie_gguf_reader_open(path.c_str(), &r, &error) == LIE_OK);
  assert(!reentrant);
  unsigned count = attempts;
  tracking = false;
  assert(lie_gguf_reader_owned_bytes(r) == live_bytes);
  assert(lie_gguf_reader_close(&r, &error) == LIE_OK && !r && !live_bytes &&
         !live_maps);
  for (unsigned n = 1; n <= count; ++n) {
    attempts = 0;
    fail_allocation = n;
    tracking = true;
    auto status = lie_gguf_reader_open(path.c_str(), &r, &error);
    tracking = false;
    fail_allocation = 0;
    assert(status == LIE_RESOURCE_LIMIT);
    assert(lie_gguf_reader_owned_bytes(r) == live_bytes);
    assert(lie_gguf_reader_close(&r, &error) == LIE_OK && !r && !live_bytes &&
           !live_maps);
  }
  for (unsigned fail : {1u, 2u}) {
    tracking = true;
    assert(lie_gguf_reader_open(path.c_str(), &r, &error) == LIE_OK);
    tracking = false;
    fail_unmap = fail;
    auto *saved = r;
    assert(lie_gguf_reader_close(&r, &error) == LIE_BACKEND_FAILED &&
           r == saved);
    assert(!lie_gguf_reader_info_get(r) && !lie_gguf_reader_metadata(r) &&
           !lie_gguf_reader_tensors(r));
    assert(lie_gguf_reader_owned_bytes(r) == live_bytes);
    reentrant = &r;
    assert(lie_gguf_reader_close(&r, &error) == LIE_OK && !r && !live_bytes &&
           !live_maps);
  }
  tracking = true;
  assert(lie_gguf_reader_open(path.c_str(), &r, &error) == LIE_OK);
  tracking = false;
  fail_close = 1;
  assert(lie_gguf_reader_close(&r, &error) == LIE_BACKEND_FAILED && r);
  assert(lie_gguf_reader_owned_bytes(r) == live_bytes);
  assert(lie_gguf_reader_close(&r, &error) == LIE_OK && !r && !live_bytes &&
         !live_maps);
  fail_map = 1;
  tracking = true;
  assert(lie_gguf_reader_open(path.c_str(), &r, &error) == LIE_RESOURCE_LIMIT &&
         r);
  tracking = false;
  fail_close = 1;
  assert(lie_gguf_reader_close(&r, &error) == LIE_BACKEND_FAILED && r);
  assert(lie_gguf_reader_owned_bytes(r) == live_bytes);
  assert(lie_gguf_reader_close(&r, &error) == LIE_OK && !r && !live_bytes &&
         !live_maps);
  std::cout << "C17 reader: " << count
            << " allocation failure points, exact retained host accounting and "
               "map/FD/reentrant retirement pass\n";
}
int main() {
  names();
  Files f;
  check_file(f.write("single.gguf", image(0, 1)), true, 1);
  check_file(f.write("single\nline.gguf", image(0, 1)), true, 1);
  auto first = f.write("split-00001-of-00002.gguf", image(0, 2));
  auto second = f.write("split-00002-of-00002.gguf", image(1, 2));
  check_file(first, true, 2);
  check_file(second, true, 2);
  faults(first);
  auto arch = f.write("arch-1-of-2.gguf", image(0, 2, 2, "qwen", true));
  f.write("arch-2-of-2.gguf", image(1, 2, 2, "", false));
  check_file(arch, true, 2);
  auto badarch = f.write("badarch-1-of-2.gguf", image(0, 2, 2, "", false));
  f.write("badarch-2-of-2.gguf", image(1, 2));
  check_file(badarch, false, 0);
  auto version = f.write("version-1-of-2.gguf", image(0, 2));
  f.write("version-2-of-2.gguf", image(1, 2, 2, "qwen", true, "", 2));
  check_file(version, false, 0);
  auto duplicate =
      f.write("dup-1-of-2.gguf", image(0, 2, 2, "qwen", true, "same"));
  f.write("dup-2-of-2.gguf", image(1, 2, 2, "qwen", true, "same"));
  check_file(duplicate, false, 0);
  auto total = f.write("total-1-of-2.gguf", image(0, 2, 3));
  f.write("total-2-of-2.gguf", image(1, 2, 3));
  check_file(total, false, 0);
  auto mismatch = f.write("number-099-of-9.gguf", image(0, 2));
  f.write("number-002-of-2.gguf", image(1, 2));
  check_file(mismatch, true, 2);
  check_file(f.write("missing-1-of-2.gguf", image(0, 2)), false, 0);
  check_file(f.write("nosplitpattern.gguf", image(0, 2)), false, 0);
  for (unsigned count : {0u, 65536u})
    check_file(
        f.write("count" + std::to_string(count) + ".gguf", image(0, count)),
        false, 0);
  check_file(f.write("boolcount.gguf", image(0, 2, 2, "qwen", true, "", 3, 7)),
             false, 0);
  auto memory = image(0, 0);
  lie_gguf_reader *r = nullptr;
  lie_error error{};
  assert(lie_gguf_reader_open_memory(memory.data(), memory.size(), &r,
                                     &error) == LIE_OK);
  size_t n = 0;
  auto *regions = lie_gguf_reader_regions(r, &n);
  assert(n == 1 && regions[0].file_descriptor == -1);
  memory.clear();
  memory.shrink_to_fit();
  assert(lie_gguf_reader_close(&r, &error) == LIE_OK && !r);
  assert(!live_maps && !live_bytes && map_calls == unmap_calls);
  std::cout << "CPU root oracle: " << file_cases << " file cases, "
            << path_cases
            << " filename grammar/format cases; no GPU or model inference\n";
}
