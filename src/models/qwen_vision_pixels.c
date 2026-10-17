/* SPDX-License-Identifier: MIT */
#include "lie/qwen_vision_pixels.h"
#include "lie/qwen_vision_resize.h"
#include "lie/vision_image_decode.h"
#include "lie/vision_image_orientation.h"
#include <stdio.h>
#include <string.h>

enum { max_encoded_bytes = 20 * 1024 * 1024 };
static const uint8_t png_magic[8] = {137, 80, 78, 71, 13, 10, 26, 10};

typedef struct {
    lie_qwen_vision_pixels_allocate allocate;
    void *context;
    uint8_t *data[2];
} buffers;

static lie_status fail(lie_error *error, lie_status status, const char *message) {
    if (error) snprintf(error->message, sizeof(error->message), "%s", message);
    return status;
}

static uint8_t *decode_allocate(void *context, size_t bytes) {
    buffers *buffer = context;
    buffer->data[0] = buffer->allocate(buffer->context, 0, bytes);
    return buffer->data[0];
}

lie_status lie_qwen_vision_pixels_prepare(
    const uint8_t *encoded, size_t encoded_bytes,
    lie_qwen_vision_pixels_allocate allocate, void *context,
    unsigned *result_slot, uint32_t *width, uint32_t *height,
    size_t *pixel_bytes, lie_error *error) {
    if (!allocate || !result_slot || !width || !height || !pixel_bytes ||
        !encoded || !encoded_bytes || encoded_bytes > max_encoded_bytes)
        return fail(error, LIE_INVALID,
            "image exceeds encoded byte limit or is empty");
    const int png = encoded_bytes >= sizeof(png_magic) &&
        memcmp(encoded, png_magic, sizeof(png_magic)) == 0;
    const int jpeg = encoded_bytes >= 2 && encoded[0] == 0xff && encoded[1] == 0xd8;
    if (!png && !jpeg)
        return fail(error, LIE_INVALID, "image must be PNG or JPEG");

    buffers buffer = {allocate, context, {NULL, NULL}};
    uint32_t w = 0, h = 0;
    lie_status status = lie_image_decode_pixels(encoded, encoded_bytes,
        decode_allocate, &buffer, &w, &h, error);
    if (status != LIE_OK) return status;
    size_t bytes = (size_t)w * h * 3;
    unsigned slot = 0;
    const unsigned orientation = png
        ? lie_image_png_orientation(encoded, encoded_bytes)
        : lie_image_jpeg_orientation(encoded, encoded_bytes);
    if (orientation != 1) {
        uint8_t *destination = allocate(context, 1, bytes);
        if (!destination)
            return fail(error, LIE_RESOURCE_LIMIT, "image orientation allocation failed");
        uint32_t ow = 0, oh = 0;
        status = lie_image_orient_rgb(buffer.data[0], w, h, orientation,
            destination, bytes, &ow, &oh, error);
        if (status != LIE_OK) return status;
        w = ow;
        h = oh;
        buffer.data[1] = destination;
        slot = 1;
    }
    uint32_t rw = 0, rh = 0;
    status = lie_qwen_vision_resize_shape(w, h, bytes, &rw, &rh, error);
    if (status != LIE_OK) return status;
    if (rw != w || rh != h) {
        const unsigned output_slot = 1u - slot;
        const size_t resized_bytes = (size_t)rw * rh * 3;
        uint8_t *destination = allocate(context, output_slot, resized_bytes);
        if (!destination)
            return fail(error, LIE_RESOURCE_LIMIT, "image resize allocation failed");
        status = lie_qwen_vision_resize_pixels(buffer.data[slot], w, h,
            destination, rw, rh, error);
        if (status != LIE_OK) return status;
        slot = output_slot;
        w = rw;
        h = rh;
        bytes = resized_bytes;
    }
    *result_slot = slot;
    *width = w;
    *height = h;
    *pixel_bytes = bytes;
    return LIE_OK;
}
