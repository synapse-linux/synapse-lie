/* SPDX-License-Identifier: MIT */
#include "lie/qwen_vision_identity.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static void hex(const uint8_t digest[32], char out[65]) {
    static const char alphabet[] = "0123456789abcdef";
    for (size_t i = 0; i < 32; ++i) {
        out[2 * i] = alphabet[digest[i] >> 4];
        out[2 * i + 1] = alphabet[digest[i] & 15];
    }
    out[64] = 0;
}

int main(void) {
    lie_qwen_vision_identity *identity = NULL;
    lie_error error = {0};
    assert(lie_qwen_vision_identity_open("encoder-test", 12, &identity, &error) == LIE_OK);
    uint8_t first[6] = {0, 1, 2, 3, 4, 5};
    uint8_t second[4] = {255, 0, 128, 17};
    uint8_t digest[32], repeat[32];
    char actual[65];
    assert(lie_qwen_vision_identity_append(identity, (lie_qwen_image_grid){7, 2, 3},
        first, sizeof(first), digest, &error) == LIE_OK);
    hex(digest, actual);
    assert(!strcmp(actual, "fc23a288f567664f534bd4e63ae46f242efe090e7a4072ef292c74fdc20d579b"));
    assert(lie_qwen_vision_identity_digest(identity, repeat, &error) == LIE_OK);
    assert(!memcmp(digest, repeat, 32));
    assert(lie_qwen_vision_identity_append(identity, (lie_qwen_image_grid){27, 1, 2},
        second, sizeof(second), digest, &error) == LIE_OK);
    hex(digest, actual);
    assert(!strcmp(actual, "4e25dad318e5b0c774d3ef0d2d8e482f7bee0dab46624c82a5c5d47295f066ad"));
    assert(lie_qwen_vision_identity_digest(identity, repeat, &error) == LIE_OK);
    assert(!memcmp(digest, repeat, 32));
    lie_qwen_vision_identity_close(&identity);
    assert(!identity);
    assert(lie_qwen_vision_identity_open(NULL, 1, &identity, &error) == LIE_INVALID);
    assert(!identity);
    puts("Qwen vision identity matches the original byte stream");
    return 0;
}
