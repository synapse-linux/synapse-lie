/* SPDX-License-Identifier: MIT */
#include "lie/qwen_vision_pixels.h"
#include "src/core/image.hpp"
#include "src/models/qwen/vision/prompt.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace {
using Bytes = std::vector<std::uint8_t>;
using Buffers = std::array<Bytes, 2>;

Bytes Read(const char* name) {
  std::ifstream source(name, std::ios::binary);
  if (!source) throw std::runtime_error("cannot read vision fixture");
  return Bytes(std::istreambuf_iterator<char>(source),
               std::istreambuf_iterator<char>());
}

std::uint8_t* Allocate(void* context, unsigned slot, std::size_t bytes) {
  if (slot > 1) return nullptr;
  try {
    auto& buffer = (*static_cast<Buffers*>(context))[slot];
    buffer.resize(bytes);
    return buffer.data();
  } catch (...) {
    return nullptr;
  }
}

std::uint8_t* Refuse(void*, unsigned, std::size_t) { return nullptr; }

std::uint8_t* RefuseSecond(void* context, unsigned slot, std::size_t bytes) {
  return slot == 1 ? nullptr : Allocate(context, slot, bytes);
}

void Compare(std::span<const std::uint8_t> encoded) {
  Buffers buffers;
  unsigned slot = 9;
  std::uint32_t width = 17, height = 23;
  std::size_t bytes = 31;
  lie_error error{};
  const auto status = lie_qwen_vision_pixels_prepare(encoded.data(),
      encoded.size(), Allocate, &buffers, &slot, &width, &height, &bytes, &error);
  bool original_ok = false;
  gufo::core::Image expected;
  try {
    expected = gufo::models::qwen::vision::ResizeImage(
        gufo::core::DecodeImage(encoded));
    original_ok = true;
  } catch (const std::exception&) {
  }
  if ((status == LIE_OK) != original_ok)
    throw std::runtime_error("vision pixel admission differs");
  if (status == LIE_OK) {
    if (slot > 1 || width != expected.width || height != expected.height ||
        bytes != expected.pixels.size() || buffers[slot] != expected.pixels)
      throw std::runtime_error("prepared RGB8 pixels differ");
  } else if (slot != 9 || width != 17 || height != 23 || bytes != 31) {
    throw std::runtime_error("failed preparation changed outputs");
  }
}

Bytes JpegOrientation(const Bytes& base, unsigned orientation) {
  Bytes tiff(26, 0);
  tiff[0] = 'I'; tiff[1] = 'I'; tiff[2] = 42; tiff[4] = 8;
  tiff[8] = 1; tiff[10] = 0x12; tiff[11] = 1;
  tiff[12] = 3; tiff[14] = 1; tiff[18] = orientation;
  Bytes encoded{0xff, 0xd8, 0xff, 0xe1, 0, 34,
                'E', 'x', 'i', 'f', 0, 0};
  encoded.insert(encoded.end(), tiff.begin(), tiff.end());
  encoded.insert(encoded.end(), base.begin() + 2, base.end());
  return encoded;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  try {
    for (int i = 1; i < argc; ++i) {
      const auto encoded = Read(argv[i]);
      Compare(encoded);
      if (encoded.size() >= 2 && encoded[0] == 0xff && encoded[1] == 0xd8)
        for (unsigned orientation = 2; orientation <= 8; ++orientation)
          Compare(JpegOrientation(encoded, orientation));
      for (std::size_t n = 1; n < encoded.size(); n +=
               encoded.size() / 16 + 1)
        Compare(std::span(encoded).first(n));
      unsigned slot = 9;
      std::uint32_t width = 17, height = 23;
      std::size_t bytes = 31;
      lie_error error{};
      if (lie_qwen_vision_pixels_prepare(encoded.data(), encoded.size(),
              Refuse, nullptr, &slot, &width, &height, &bytes, &error) !=
              LIE_RESOURCE_LIMIT || slot != 9 || width != 17 ||
          height != 23 || bytes != 31)
        throw std::runtime_error("allocation refusal changed outputs");
      if (encoded.size() >= 2 && encoded[0] == 0xff && encoded[1] == 0xd8) {
        Buffers refused_buffers;
        const auto oriented = JpegOrientation(encoded, 6);
        if (lie_qwen_vision_pixels_prepare(oriented.data(), oriented.size(),
                RefuseSecond, &refused_buffers, &slot, &width, &height,
                &bytes, &error) != LIE_RESOURCE_LIMIT || slot != 9 ||
            width != 17 || height != 23 || bytes != 31)
          throw std::runtime_error("orientation allocation refusal changed outputs");
      }
    }
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "vision pixel preparation: %s\n", ex.what());
    return 1;
  }
  return 0;
}
