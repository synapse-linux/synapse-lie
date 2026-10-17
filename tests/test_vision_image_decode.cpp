/* SPDX-License-Identifier: MIT */
/* Byte parity against the independently pinned original Gufo pixel decoder. */
#include "lie/vision_image_decode.h"
#include "src/core/image.hpp"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace {
using Bytes = std::vector<std::uint8_t>;

Bytes read(const char *path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) throw std::runtime_error("cannot read image decode fixture");
  return Bytes(std::istreambuf_iterator<char>(stream),
               std::istreambuf_iterator<char>());
}

std::uint8_t *allocate(void *context, std::size_t length) {
  auto *pixels = static_cast<Bytes *>(context);
  try {
    pixels->resize(length);
    return pixels->data();
  } catch (...) {
    return nullptr;
  }
}

std::uint8_t *refuse(void *, std::size_t) { return nullptr; }

void compare(const Bytes &encoded) {
  const auto original = gufo::core::DecodeImage(encoded);
  Bytes actual;
  std::uint32_t width = 17, height = 23;
  lie_error error{};
  const auto status = lie_image_decode_pixels(encoded.data(), encoded.size(),
                                              allocate, &actual, &width,
                                              &height, &error);
  if (status != LIE_OK)
    throw std::runtime_error(error.message);
  if (width != original.width || height != original.height ||
      actual != original.pixels)
    throw std::runtime_error("C17 pixel decode differs from pinned Gufo");
  width = 17;
  height = 23;
  if (lie_image_decode_pixels(encoded.data(), encoded.size(), refuse, nullptr,
                              &width, &height, &error) != LIE_RESOURCE_LIMIT ||
      width != 17 || height != 23)
    throw std::runtime_error("allocation refusal changed output dimensions");
}

void malformed(const Bytes &base) {
  Bytes output;
  lie_error error{};
  for (std::size_t length = 0; length < base.size(); ++length) {
    std::uint32_t width = 17, height = 23;
    const auto status = lie_image_decode_pixels(base.data(), length, allocate,
                                                &output, &width, &height,
                                                &error);
    bool original_ok = false;
    gufo::core::Image original;
    try {
      original = gufo::core::DecodeImage({base.data(), length});
      original_ok = true;
    } catch (const std::exception &) {
    }
    if ((status == LIE_OK) != original_ok)
      throw std::runtime_error("truncated image acceptance differs");
    if (status == LIE_OK) {
      if (width != original.width || height != original.height ||
          output != original.pixels)
        throw std::runtime_error("accepted truncated image differs");
    } else if (width != 17 || height != 23) {
      throw std::runtime_error("rejected image changed output dimensions");
    }
  }
}
}  // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 2) return 2;
    for (int i = 1; i < argc; ++i) {
      const auto encoded = read(argv[i]);
      compare(encoded);
      malformed(encoded);
    }
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "image decode parity: %s\n", ex.what());
    return 1;
  }
  return 0;
}
