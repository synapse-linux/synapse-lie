/* SPDX-License-Identifier: MIT */
/* Frozen hashes from the pinned C++ ResizeImage, generated before the port. */
#include "lie/qwen_vision_resize.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    uint32_t width, height, resized_width, resized_height;
    uint64_t hash;
} case_info;

static uint64_t hash_bytes(const uint8_t *bytes, size_t count) {
    uint64_t hash = UINT64_C(1469598103934665603);
    for (size_t i = 0; i < count; ++i) {
        hash ^= bytes[i];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

int main(void) {
    static const case_info cases[] = {
        {1, 1, 256, 256, UINT64_C(7995416045198050179)},
        {31, 31, 256, 256, UINT64_C(5910330447829899997)},
        {33, 61, 192, 352, UINT64_C(13941845635244009348)},
        {224, 224, 256, 256, UINT64_C(3272874722252600797)},
        {256, 128, 384, 192, UINT64_C(4792567453178002217)},
        {128, 256, 192, 384, UINT64_C(17044453464349342851)},
        {512, 512, 512, 512, UINT64_C(4525999379480584115)},
        {1024, 512, 1024, 512, UINT64_C(14274716249200702966)},
        {4095, 65, 4096, 64, UINT64_C(6711104381733758846)},
        {65, 4095, 64, 4096, UINT64_C(11272414646843531798)},
    };
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
        const case_info *test = &cases[c];
        const size_t input_bytes = (size_t)test->width * test->height * 3;
        uint8_t *input = malloc(input_bytes);
        assert(input);
        for (size_t i = 0; i < input_bytes; ++i)
            input[i] = (uint8_t)((i * 131u + i / 19u * 7u + 49u) & 255u);
        uint32_t width = 0, height = 0;
        lie_error error = {0};
        assert(lie_qwen_vision_resize_shape(test->width, test->height,
            input_bytes, &width, &height, &error) == LIE_OK);
        assert(width == test->resized_width && height == test->resized_height);
        const size_t output_bytes = (size_t)width * height * 3;
        uint8_t *output = malloc(output_bytes);
        assert(output);
        assert(lie_qwen_vision_resize_pixels(input, test->width, test->height,
            output, width, height, &error) == LIE_OK);
        assert(hash_bytes(output, output_bytes) == test->hash);
        free(output);
        free(input);
    }
    uint32_t width = 7, height = 9;
    lie_error error = {0};
    assert(lie_qwen_vision_resize_shape(0, 1, 0, &width, &height, &error) == LIE_INVALID);
    assert(width == 7 && height == 9);
    assert(lie_qwen_vision_resize_shape(201, 1, 603, &width, &height, &error) == LIE_INVALID);
    assert(lie_qwen_vision_resize_shape(2, 2, 11, &width, &height, &error) == LIE_INVALID);
    uint8_t input[12] = {0}, output[12] = {0};
    assert(lie_qwen_vision_resize_pixels(input, 2, 2, output, 2, 2, &error) == LIE_INVALID);
    puts("qwen vision resize: 10 pinned C++ pixel hashes and invalid shapes pass");
    return 0;
}
