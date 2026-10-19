/* SPDX-License-Identifier: MIT */
/* Algorithm and format behavior: pinned Gufo f783fedb, MIT, src/core/image.cpp. */
#include "lie/vision_image_decode.h"

#include <stdio.h>
#include <jpeglib.h>
#include <png.h>

#include <setjmp.h>
#include <stdlib.h>
#include <string.h>

#define MAX_ENCODED (20u * 1024u * 1024u)
#define MAX_PIXELS (32u * 1024u * 1024u)

static lie_status fail(lie_error *error, lie_status status,
                       const char *message) {
  if (error) snprintf(error->message, sizeof(error->message), "%s", message);
  return status;
}

static int valid_dimensions(uint32_t width, uint32_t height) {
  return width && height && (uint64_t)width * height <= MAX_PIXELS;
}

typedef struct {
  struct jpeg_error_mgr manager;
  jmp_buf jump;
} jpeg_failure;

typedef struct {
  struct jpeg_decompress_struct decoder;
  jpeg_failure failure;
  uint8_t *cmyk_row;
  int created;
} jpeg_state;

static void jpeg_error_exit(j_common_ptr common) {
  jpeg_failure *failure = (jpeg_failure *)common->err;
  longjmp(failure->jump, 1);
}

static void jpeg_silent_message(j_common_ptr common) { (void)common; }

static void jpeg_close(jpeg_state *state) {
  if (state->created) jpeg_destroy_decompress(&state->decoder);
  free(state->cmyk_row);
  free(state);
}

static lie_status decode_jpeg(const uint8_t *encoded, size_t length,
                              lie_image_rgb_allocate allocate, void *context,
                              uint32_t *width, uint32_t *height,
                              lie_error *error) {
  jpeg_state *state = calloc(1, sizeof(*state));
  if (!state) return fail(error, LIE_RESOURCE_LIMIT, "image decoder allocation failed");
  state->decoder.err = jpeg_std_error(&state->failure.manager);
  state->failure.manager.error_exit = jpeg_error_exit;
  state->failure.manager.output_message = jpeg_silent_message;
  if (setjmp(state->failure.jump)) {
    jpeg_close(state);
    return fail(error, LIE_INVALID, "invalid JPEG image");
  }
  jpeg_create_decompress(&state->decoder);
  state->created = 1;
  jpeg_mem_src(&state->decoder, encoded, length);
  if (jpeg_read_header(&state->decoder, TRUE) != JPEG_HEADER_OK) {
    jpeg_close(state);
    return fail(error, LIE_INVALID, "invalid JPEG header");
  }
  if (!valid_dimensions(state->decoder.image_width,
                        state->decoder.image_height)) {
    jpeg_close(state);
    return fail(error, LIE_INVALID,
                "image dimensions exceed the decoded pixel limit");
  }
  int cmyk = state->decoder.jpeg_color_space == JCS_CMYK ||
             state->decoder.jpeg_color_space == JCS_YCCK;
  state->decoder.out_color_space = cmyk ? JCS_CMYK : JCS_RGB;
  jpeg_start_decompress(&state->decoder);
  const uint32_t w = state->decoder.output_width;
  const uint32_t h = state->decoder.output_height;
  if (!valid_dimensions(w, h)) {
    jpeg_close(state);
    return fail(error, LIE_INVALID,
                "image dimensions exceed the decoded pixel limit");
  }
  if (cmyk) {
    state->cmyk_row = malloc((size_t)w * 4);
    if (!state->cmyk_row) {
      jpeg_close(state);
      return fail(error, LIE_RESOURCE_LIMIT, "image decoder allocation failed");
    }
  }
  uint8_t *pixels = allocate(context, (size_t)w * h * 3);
  if (!pixels) {
    jpeg_close(state);
    return fail(error, LIE_RESOURCE_LIMIT, "image pixel allocation failed");
  }
  while (state->decoder.output_scanline < state->decoder.output_height) {
    uint8_t *rgb = pixels + (size_t)state->decoder.output_scanline * w * 3;
    JSAMPROW row = cmyk ? state->cmyk_row : rgb;
    if (jpeg_read_scanlines(&state->decoder, &row, 1) != 1) {
      jpeg_close(state);
      return fail(error, LIE_INVALID, "truncated JPEG image");
    }
    if (cmyk) {
      for (size_t x = 0; x < w; ++x) {
        for (size_t channel = 0; channel < 3; ++channel) {
          const unsigned product =
              (unsigned)row[x * 4 + channel] * row[x * 4 + 3] + 128;
          rgb[x * 3 + channel] =
              (uint8_t)((product + (product >> 8)) >> 8);
        }
      }
    }
  }
  jpeg_finish_decompress(&state->decoder);
  if (state->failure.manager.num_warnings) {
    jpeg_close(state);
    return fail(error, LIE_INVALID, "corrupt or truncated JPEG image");
  }
  jpeg_close(state);
  *width = w;
  *height = h;
  return LIE_OK;
}

typedef struct {
  png_structp png;
  png_infop info;
  const uint8_t *encoded;
  size_t length;
  size_t offset;
  uint8_t *gray16;
  png_bytep *rows;
} png_state;

static void png_close(png_state *state) {
  if (state->png) png_destroy_read_struct(&state->png, &state->info, NULL);
  free(state->rows);
  free(state->gray16);
  free(state);
}

static void png_error_exit(png_structp png, png_const_charp message) {
  (void)message;
  png_longjmp(png, 1);
}

static void png_silent_message(png_structp png, png_const_charp message) {
  (void)png;
  (void)message;
}

static void png_read(png_structp png, png_bytep output, png_size_t count) {
  png_state *state = png_get_io_ptr(png);
  if (state->offset > state->length || count > state->length - state->offset)
    png_error(png, "truncated PNG");
  memcpy(output, state->encoded + state->offset, count);
  state->offset += count;
}

static lie_status decode_png(const uint8_t *encoded, size_t length,
                             lie_image_rgb_allocate allocate, void *context,
                             uint32_t *width, uint32_t *height,
                             lie_error *error) {
  png_state *state = calloc(1, sizeof(*state));
  if (!state) return fail(error, LIE_RESOURCE_LIMIT, "image decoder allocation failed");
  state->encoded = encoded;
  state->length = length;
  state->png = png_create_read_struct(PNG_LIBPNG_VER_STRING, NULL,
                                       png_error_exit, png_silent_message);
  if (!state->png) {
    png_close(state);
    return fail(error, LIE_BACKEND_FAILED, "cannot initialize PNG decoder");
  }
  state->info = png_create_info_struct(state->png);
  if (!state->info) {
    png_close(state);
    return fail(error, LIE_BACKEND_FAILED, "cannot initialize PNG metadata");
  }
  if (setjmp(png_jmpbuf(state->png))) {
    png_close(state);
    return fail(error, LIE_INVALID, "invalid PNG image");
  }
  png_set_read_fn(state->png, state, png_read);
  png_read_info(state->png, state->info);
  const uint32_t w = png_get_image_width(state->png, state->info);
  const uint32_t h = png_get_image_height(state->png, state->info);
  if (!valid_dimensions(w, h)) {
    png_close(state);
    return fail(error, LIE_INVALID,
                "image dimensions exceed the decoded pixel limit");
  }
  const int depth = png_get_bit_depth(state->png, state->info);
  const int color = png_get_color_type(state->png, state->info);
  const int gray16 = color == PNG_COLOR_TYPE_GRAY && depth == 16;
  /* Preserve Pillow RGB conversion: no gamma/ICC, alpha compositing or
   * 16-bit gray high-byte truncation. */
  if (color == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(state->png);
  if (color == PNG_COLOR_TYPE_GRAY && depth < 8)
    png_set_expand_gray_1_2_4_to_8(state->png);
  if (depth == 16 && !gray16) png_set_strip_16(state->png);
  if ((color == PNG_COLOR_TYPE_GRAY || color == PNG_COLOR_TYPE_GRAY_ALPHA) &&
      !gray16)
    png_set_gray_to_rgb(state->png);
  png_set_strip_alpha(state->png);
  (void)png_set_interlace_handling(state->png);
  png_read_update_info(state->png, state->info);
  const size_t row_bytes = (size_t)w * (gray16 ? 2 : 3);
  if (png_get_rowbytes(state->png, state->info) != row_bytes) {
    png_close(state);
    return fail(error, LIE_INVALID, "unsupported PNG pixel layout");
  }
  if (gray16) {
    state->gray16 = malloc(row_bytes * h);
    if (!state->gray16) {
      png_close(state);
      return fail(error, LIE_RESOURCE_LIMIT, "image decoder allocation failed");
    }
  }
  state->rows = malloc((size_t)h * sizeof(*state->rows));
  if (!state->rows) {
    png_close(state);
    return fail(error, LIE_RESOURCE_LIMIT, "image decoder allocation failed");
  }
  uint8_t *pixels = allocate(context, (size_t)w * h * 3);
  if (!pixels) {
    png_close(state);
    return fail(error, LIE_RESOURCE_LIMIT, "image pixel allocation failed");
  }
  uint8_t *source = gray16 ? state->gray16 : pixels;
  for (size_t y = 0; y < h; ++y)
    state->rows[y] = source + y * row_bytes;
  png_read_image(state->png, state->rows);
  png_read_end(state->png, state->info);
  if (gray16) {
    for (size_t i = 0; i < (size_t)w * h; ++i) {
      unsigned value = ((unsigned)source[i * 2] << 8) | source[i * 2 + 1];
      uint8_t code = (uint8_t)(value < 255 ? value : 255);
      pixels[i * 3] = code;
      pixels[i * 3 + 1] = code;
      pixels[i * 3 + 2] = code;
    }
  }
  png_close(state);
  *width = w;
  *height = h;
  return LIE_OK;
}

lie_status lie_image_decode_pixels(const uint8_t *encoded, size_t length,
                                   lie_image_rgb_allocate allocate,
                                   void *context, uint32_t *width,
                                   uint32_t *height, lie_error *error) {
  if (!encoded || !allocate || !width || !height || !length ||
      length > MAX_ENCODED)
    return fail(error, LIE_INVALID,
                "image exceeds encoded byte limit or is empty");
  if (length >= 8 && !png_sig_cmp(encoded, 0, 8))
    return decode_png(encoded, length, allocate, context, width, height, error);
  if (length >= 2 && encoded[0] == 0xff && encoded[1] == 0xd8)
    return decode_jpeg(encoded, length, allocate, context, width, height, error);
  return fail(error, LIE_INVALID, "image must be PNG or JPEG");
}
