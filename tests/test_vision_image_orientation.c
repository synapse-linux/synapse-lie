/* SPDX-License-Identifier: MIT */
#include "lie/vision_image_orientation.h"

#include <stdio.h>
#include <string.h>

#define CHECK(condition) do { if (!(condition)) { \
  fprintf(stderr, "orientation check failed at line %d\n", __LINE__); \
  return 1; \
} } while (0)

static void make_tiff(uint8_t out[26], unsigned orientation) {
  memset(out, 0, 26);
  out[0] = 'I'; out[1] = 'I'; out[2] = 42; out[4] = 8;
  out[8] = 1;                  /* one IFD entry */
  out[10] = 0x12; out[11] = 1; /* orientation tag */
  out[12] = 3;                 /* short */
  out[14] = 1;                 /* one value */
  out[18] = (uint8_t)orientation;
}

int main(void) {
  static const uint8_t maps[8][6] = {
    {1,2,3,4,5,6}, {3,2,1,6,5,4}, {6,5,4,3,2,1}, {4,5,6,1,2,3},
    {1,4,2,5,3,6}, {4,1,5,2,6,3}, {6,3,5,2,4,1}, {3,6,2,5,1,4}
  };
  uint8_t source[18], output[18], tiff[26], png[46], jpeg[38];
  for (size_t i = 0; i < 6; ++i)
    for (size_t channel = 0; channel < 3; ++channel)
      source[i * 3 + channel] = (uint8_t)(i + 1);
  for (unsigned orientation = 1; orientation <= 8; ++orientation) {
    make_tiff(tiff, orientation);
    memset(png, 0, sizeof(png));
    memcpy(png, "\x89PNG\r\n\x1a\n", 8);
    png[11] = 26;
    memcpy(png + 12, "eXIf", 4);
    memcpy(png + 16, tiff, 26);
    memset(jpeg, 0, sizeof(jpeg));
    jpeg[0] = 0xff; jpeg[1] = 0xd8; jpeg[2] = 0xff; jpeg[3] = 0xe1;
    jpeg[5] = 34;
    memcpy(jpeg + 6, "Exif\0\0", 6);
    memcpy(jpeg + 12, tiff, 26);
    CHECK(lie_image_png_orientation(png, sizeof(png)) == orientation);
    CHECK(lie_image_jpeg_orientation(jpeg, sizeof(jpeg)) == orientation);
    uint32_t width = 0, height = 0;
    lie_error error = {{0}};
    CHECK(lie_image_orient_rgb(source, 3, 2, orientation, output,
                               sizeof(output), &width, &height, &error) == LIE_OK);
    CHECK(width == (orientation >= 5 ? 2u : 3u));
    CHECK(height == (orientation >= 5 ? 3u : 2u));
    for (size_t i = 0; i < 6; ++i)
      for (size_t channel = 0; channel < 3; ++channel)
        CHECK(output[i * 3 + channel] == maps[orientation - 1][i]);
  }
  /* A big-endian EXIF IFD uses the high half of the value field. */
  make_tiff(tiff, 6);
  tiff[0] = 'M'; tiff[1] = 'M'; tiff[2] = 0; tiff[3] = 42;
  tiff[4] = 0; tiff[7] = 8; tiff[8] = 0; tiff[9] = 1;
  tiff[10] = 1; tiff[11] = 0x12; tiff[12] = 0; tiff[13] = 3;
  tiff[14] = 0; tiff[15] = 0; tiff[16] = 0; tiff[17] = 1;
  tiff[18] = 0; tiff[19] = 6;
  memcpy(png + 16, tiff, 26);
  memcpy(jpeg + 12, tiff, 26);
  CHECK(lie_image_png_orientation(png, sizeof(png)) == 6);
  CHECK(lie_image_jpeg_orientation(jpeg, sizeof(jpeg)) == 6);
  CHECK(lie_image_png_orientation(png, 15) == 1);
  CHECK(lie_image_jpeg_orientation(jpeg, 5) == 1);
  CHECK(lie_image_png_orientation(NULL, 1) == 1);
  CHECK(lie_image_jpeg_orientation(NULL, 1) == 1);
  uint8_t malformed[64];
  for (unsigned seed = 0; seed < 32; ++seed) {
    for (size_t i = 0; i < sizeof(malformed); ++i)
      malformed[i] = (uint8_t)(seed * 47u + i * 139u);
    for (size_t length = 0; length <= sizeof(malformed); ++length) {
      unsigned p = lie_image_png_orientation(malformed, length);
      unsigned j = lie_image_jpeg_orientation(malformed, length);
      CHECK(p >= 1 && p <= 8 && j >= 1 && j <= 8);
    }
  }
  memset(output, 0xa5, sizeof(output));
  uint32_t width = 55, height = 66;
  lie_error error = {{0}};
  CHECK(lie_image_orient_rgb(source, 3, 2, 3, output, 17,
                             &width, &height, &error) == LIE_INVALID);
  CHECK(width == 55 && height == 66 && output[0] == 0xa5);
  CHECK(lie_image_orient_rgb(source, 3, 2, 9, output, sizeof(output),
                             &width, &height, &error) == LIE_INVALID);
  CHECK(width == 55 && height == 66 && output[0] == 0xa5);
  CHECK(lie_image_orient_rgb(source, 3, 2, 1, source, sizeof(source),
                             &width, &height, &error) == LIE_INVALID);
  CHECK(width == 55 && height == 66 && source[0] == 1);
  return 0;
}
