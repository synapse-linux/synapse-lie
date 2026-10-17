/* SPDX-License-Identifier: MIT */
#include "lie/qwen_vision_identity.h"
#include <openssl/evp.h>
#include <stdio.h>
#include <stdlib.h>

struct lie_qwen_vision_identity { EVP_MD_CTX *hash; };
static const char domain[] = "qwen38-image-bicubic-rgb8-bf16-v1";

static lie_status fail(lie_error *error, lie_status status, const char *message) {
    if (error) snprintf(error->message, sizeof(error->message), "%s", message);
    return status;
}

lie_status lie_qwen_vision_identity_open(const char *encoder, size_t encoder_bytes,
    lie_qwen_vision_identity **out, lie_error *error) {
    if (!out || *out || (!encoder && encoder_bytes))
        return fail(error, LIE_INVALID, "invalid Qwen image identity input");
    lie_qwen_vision_identity *identity = calloc(1, sizeof(*identity));
    if (!identity) return fail(error, LIE_RESOURCE_LIMIT, "Qwen image identity allocation failed");
    identity->hash = EVP_MD_CTX_new();
    if (!identity->hash) {
        free(identity);
        return fail(error, LIE_RESOURCE_LIMIT, "Qwen image identity allocation failed");
    }
    if (EVP_DigestInit_ex(identity->hash, EVP_sha256(), NULL) != 1 ||
        EVP_DigestUpdate(identity->hash, domain, sizeof(domain) - 1) != 1 ||
        EVP_DigestUpdate(identity->hash, encoder ? encoder : "", encoder_bytes) != 1) {
        lie_qwen_vision_identity_close(&identity);
        return fail(error, LIE_BACKEND_FAILED, "Qwen image identity initialization failed");
    }
    *out = identity;
    return LIE_OK;
}

lie_status lie_qwen_vision_identity_digest(const lie_qwen_vision_identity *identity,
    uint8_t out[32], lie_error *error) {
    if (!identity || !out) return fail(error, LIE_INVALID, "invalid Qwen image identity digest");
    EVP_MD_CTX *copy = EVP_MD_CTX_new();
    if (!copy) return fail(error, LIE_RESOURCE_LIMIT, "Qwen image identity allocation failed");
    unsigned int bytes = 0;
    int ok = EVP_MD_CTX_copy_ex(copy, identity->hash) == 1 &&
        EVP_DigestFinal_ex(copy, out, &bytes) == 1 && bytes == 32;
    EVP_MD_CTX_free(copy);
    return ok ? LIE_OK : fail(error, LIE_BACKEND_FAILED, "Qwen image identity digest failed");
}

lie_status lie_qwen_vision_identity_append(lie_qwen_vision_identity *identity,
    lie_qwen_image_grid grid, const uint8_t *pixels, size_t pixel_bytes,
    uint8_t prefix[32], lie_error *error) {
    if (!identity || !prefix || (!pixels && pixel_bytes))
        return fail(error, LIE_INVALID, "invalid Qwen image identity append");
    const uint32_t values[3] = {grid.offset, grid.height, grid.width};
    uint8_t encoded[12];
    for (size_t i = 0; i < 3; ++i)
        for (size_t j = 0; j < 4; ++j)
            encoded[4 * i + j] = (uint8_t)(values[i] >> (8 * j));
    if (EVP_DigestUpdate(identity->hash, encoded, sizeof(encoded)) != 1 ||
        EVP_DigestUpdate(identity->hash, pixels ? pixels : (const uint8_t *)"", pixel_bytes) != 1)
        return fail(error, LIE_BACKEND_FAILED, "Qwen image identity update failed");
    return lie_qwen_vision_identity_digest(identity, prefix, error);
}

void lie_qwen_vision_identity_close(lie_qwen_vision_identity **identity) {
    if (!identity || !*identity) return;
    EVP_MD_CTX_free((*identity)->hash);
    free(*identity);
    *identity = NULL;
}
