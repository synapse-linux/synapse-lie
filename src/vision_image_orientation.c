/* SPDX-License-Identifier: MIT */
/* Source behavior: pinned Gufo f783fedb, MIT, src/core/image.cpp. */
#include "lie/vision_image_orientation.h"

#include <stdio.h>
#include <string.h>

static unsigned read_tiff(const uint8_t *data, size_t length, size_t offset,
                          size_t count, int little) {
  if (offset > length || count > length - offset || count > 4) return 0;
  unsigned value = 0;
  for (size_t i = 0; i < count; ++i)
    value |= (unsigned)data[offset + i]
             << (8 * (little ? i : count - 1 - i));
  return value;
}

static unsigned tiff_orientation(const uint8_t *data, size_t length) {
  if (!data || length < 8) return 1;
  int little = data[0] == 'I' && data[1] == 'I';
  if (!little && !(data[0] == 'M' && data[1] == 'M')) return 1;
  if (read_tiff(data, length, 2, 2, little) != 42) return 1;
  size_t ifd = read_tiff(data, length, 4, 4, little);
  if (ifd > length || length - ifd < 2) return 1;
  size_t count = read_tiff(data, length, ifd, 2, little);
  if (count > (length - ifd - 2) / 12) return 1;
  for (size_t i = 0; i < count; ++i) {
    size_t at = ifd + 2 + i * 12;
    if (read_tiff(data, length, at, 2, little) == 0x112 &&
        read_tiff(data, length, at + 2, 2, little) == 3 &&
        read_tiff(data, length, at + 4, 4, little) == 1) {
      unsigned value = read_tiff(data, length, at + 8, 2, little);
      return value >= 1 && value <= 8 ? value : 1;
    }
  }
  return 1;
}

unsigned lie_image_jpeg_orientation(const uint8_t *data, size_t length) {
  if (!data) return 1;
  for (size_t at = 2; at < length;) {
    if (data[at] != 0xff) break;
    while (at < length && data[at] == 0xff) ++at;
    if (at == length) break;
    unsigned marker = data[at++];
    if (marker == 0xda || marker == 0xd9) break;
    if (marker == 0x01 || marker == 0xd8 ||
        (marker >= 0xd0 && marker <= 0xd7)) continue;
    if (length - at < 2) break;
    size_t segment = ((unsigned)data[at] << 8) | data[at + 1];
    if (segment < 2 || segment > length - at) break;
    if (marker == 0xe1 && segment - 2 >= 14 &&
        memcmp(data + at + 2, "Exif\0\0", 6) == 0)
      return tiff_orientation(data + at + 8, segment - 8);
    at += segment;
  }
  return 1;
}

unsigned lie_image_png_orientation(const uint8_t *data, size_t length) {
  if (!data) return 1;
  for (size_t at = 8; at <= length && length - at >= 12;) {
    size_t segment = (size_t)data[at] << 24 |
                     (size_t)data[at + 1] << 16 |
                     (size_t)data[at + 2] << 8 | data[at + 3];
    if (segment > length - at - 12) break;
    if (memcmp(data + at + 4, "eXIf", 4) == 0)
      return tiff_orientation(data + at + 8, segment);
    at += segment + 12;
  }
  return 1;
}

static lie_status invalid(lie_error *error, const char *message) {
  if (error) snprintf(error->message, sizeof(error->message), "%s", message);
  return LIE_INVALID;
}

lie_status lie_image_orient_rgb(const uint8_t *source, uint32_t width,
                                uint32_t height, unsigned orientation,
                                uint8_t *destination, size_t capacity,
                                uint32_t *out_width, uint32_t *out_height,
                                lie_error *error) {
  if (!source || !destination || !out_width || !out_height ||
      !width || !height || (uint64_t)width * height > 32u * 1024u * 1024u ||
      orientation < 1 || orientation > 8)
    return invalid(error, "invalid image orientation input");
  size_t bytes = (size_t)width * height * 3;
  if (capacity < bytes)
    return invalid(error, "image orientation output is too small");
  uintptr_t from = (uintptr_t)source, to = (uintptr_t)destination;
  if ((from <= to && to - from < bytes) ||
      (to < from && from - to < bytes))
    return invalid(error, "image orientation buffers overlap");
  uint32_t result_width = orientation >= 5 ? height : width;
  uint32_t result_height = orientation >= 5 ? width : height;
  for (uint32_t y = 0; y < result_height; ++y) {
    for (uint32_t x = 0; x < result_width; ++x) {
      uint32_t sx = x, sy = y;
      switch (orientation) {
        case 2: sx = width - 1 - x; break;
        case 3: sx = width - 1 - x; sy = height - 1 - y; break;
        case 4: sy = height - 1 - y; break;
        case 5: sx = y; sy = x; break;
        case 6: sx = y; sy = height - 1 - x; break;
        case 7: sx = width - 1 - y; sy = height - 1 - x; break;
        case 8: sx = width - 1 - y; sy = x; break;
        default: break;
      }
      memcpy(destination + ((size_t)y * result_width + x) * 3,
             source + ((size_t)sy * width + sx) * 3, 3);
    }
  }
  *out_width = result_width;
  *out_height = result_height;
  return LIE_OK;
}
