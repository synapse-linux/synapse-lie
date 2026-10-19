/* SPDX-License-Identifier: MIT */
/* Compare C17 EXIF/RGB8 behavior with the independently pinned Gufo decoder. */
#include "lie/vision_image_orientation.h"
#include "src/core/image.hpp"

#include <zlib.h>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace {
using Bytes = std::vector<std::uint8_t>;

Bytes read(const char* path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) throw std::runtime_error("cannot read orientation fixture");
  return Bytes(std::istreambuf_iterator<char>(stream),
               std::istreambuf_iterator<char>());
}

Bytes tiff(unsigned orientation) {
  Bytes bytes(26);
  bytes[0] = 'I'; bytes[1] = 'I'; bytes[2] = 42; bytes[4] = 8;
  bytes[8] = 1;
  bytes[10] = 0x12; bytes[11] = 1;
  bytes[12] = 3; bytes[14] = 1;
  bytes[18] = static_cast<std::uint8_t>(orientation);
  return bytes;
}

Bytes png_exif(const Bytes& base, unsigned orientation) {
  if (base.size() < 33) throw std::runtime_error("short PNG fixture");
  const Bytes metadata = tiff(orientation);
  Bytes result(base.begin(), base.begin() + 33);
  result.insert(result.end(), {0, 0, 0, 26, 'e', 'X', 'I', 'f'});
  result.insert(result.end(), metadata.begin(), metadata.end());
  uLong crc = crc32(0L, Z_NULL, 0);
  crc = crc32(crc, result.data() + 37, 4 + metadata.size());
  for (int shift = 24; shift >= 0; shift -= 8)
    result.push_back(static_cast<std::uint8_t>(crc >> shift));
  result.insert(result.end(), base.begin() + 33, base.end());
  return result;
}

Bytes jpeg_exif(const Bytes& base, unsigned orientation) {
  if (base.size() < 2 || base[0] != 0xff || base[1] != 0xd8)
    throw std::runtime_error("invalid JPEG fixture");
  const Bytes metadata = tiff(orientation);
  Bytes result(base.begin(), base.begin() + 2);
  result.insert(result.end(), {0xff, 0xe1, 0, 34, 'E', 'x', 'i', 'f', 0, 0});
  result.insert(result.end(), metadata.begin(), metadata.end());
  result.insert(result.end(), base.begin() + 2, base.end());
  return result;
}

void compare(const Bytes& base, bool png, unsigned orientation) {
  const auto encoded = png ? png_exif(base, orientation)
                           : jpeg_exif(base, orientation);
  const unsigned detected = png
      ? lie_image_png_orientation(encoded.data(), encoded.size())
      : lie_image_jpeg_orientation(encoded.data(), encoded.size());
  if (detected != orientation) throw std::runtime_error("EXIF mismatch");
  const auto unrotated = gufo::core::DecodeImage(base);
  const auto oracle = gufo::core::DecodeImage(encoded);
  Bytes owned(unrotated.pixels.size());
  uint32_t width = 0, height = 0;
  lie_error error{};
  if (lie_image_orient_rgb(unrotated.pixels.data(), unrotated.width,
                           unrotated.height, detected, owned.data(),
                           owned.size(), &width, &height, &error) != LIE_OK)
    throw std::runtime_error(error.message);
  if (width != oracle.width || height != oracle.height ||
      owned != oracle.pixels)
    throw std::runtime_error("RGB8 orientation differs from pinned decoder");
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  try {
    const Bytes png = read(argv[1]);
    const Bytes jpeg = read(argv[2]);
    for (unsigned orientation = 1; orientation <= 8; ++orientation) {
      compare(png, true, orientation);
      compare(jpeg, false, orientation);
    }
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "image orientation oracle: %s\n", ex.what());
    return 1;
  }
  return 0;
}
