/* SPDX-License-Identifier: MIT */
#include "lie/qwen_snapshot_host.h"
#include <limits.h>
#include <stdio.h>
#include <string.h>

static const uint8_t magic[8] = {'Q', 'F', 'N', 'S', 'E', 'S', 'S', '1'};
_Static_assert(sizeof(lie_qwen_snapshot_header) == 120,
               "Qwen snapshot version 14 header layout changed");
static lie_status fail(lie_error *error, const char *message) {
    if (error) snprintf(error->message, sizeof(error->message), "%s", message);
    return LIE_INVALID;
}
lie_status lie_qwen_snapshot_host_size(uint32_t token_count,
    uint32_t vocab_size, size_t image_identity_bytes, size_t *out,
    lie_error *error) {
    if (!out || !vocab_size ||
        (image_identity_bytes != 0 && image_identity_bytes != 32))
        return fail(error, "invalid Qwen snapshot host dimensions");
    const uint64_t bytes = sizeof(lie_qwen_snapshot_header) +
        (uint64_t)image_identity_bytes + (uint64_t)token_count * sizeof(int32_t) +
        (uint64_t)vocab_size * sizeof(float);
    if (bytes > SIZE_MAX)
        return fail(error, "Qwen snapshot host bytes exceed address space");
    *out = (size_t)bytes;
    return LIE_OK;
}
lie_status lie_qwen_snapshot_host_pack(uint8_t *payload, size_t payload_bytes,
    const lie_qwen_snapshot_header *header, const uint8_t *image_identity,
    const int32_t *tokens, const float *logits, size_t *executor_offset,
    lie_error *error) {
    if (!payload || !header || !header->token_count || !tokens || !logits ||
        !executor_offset ||
        (header->image_identity_bytes && !image_identity) ||
        memcmp(header->magic, magic, sizeof(magic)) != 0 ||
        header->version != LIE_QWEN_SNAPSHOT_VERSION)
        return fail(error, "invalid Qwen snapshot host input");
    size_t host_bytes = 0;
    if (lie_qwen_snapshot_host_size(header->token_count, header->vocab_size,
            header->image_identity_bytes, &host_bytes, error) != LIE_OK)
        return LIE_INVALID;
    if (payload_bytes < host_bytes || header->executor_bytes > payload_bytes - host_bytes ||
        header->executor_bytes != payload_bytes - host_bytes)
        return fail(error, "Qwen snapshot payload size differs");
    uint8_t *cursor = payload;
    memcpy(cursor, header, sizeof(*header)); cursor += sizeof(*header);
    if (header->image_identity_bytes)
        memcpy(cursor, image_identity, header->image_identity_bytes);
    cursor += header->image_identity_bytes;
    memcpy(cursor, tokens, (size_t)header->token_count * sizeof(int32_t));
    cursor += (size_t)header->token_count * sizeof(int32_t);
    memcpy(cursor, logits, (size_t)header->vocab_size * sizeof(float));
    *executor_offset = host_bytes;
    return LIE_OK;
}
lie_status lie_qwen_snapshot_host_parse(const uint8_t *payload,
    size_t payload_bytes, uint32_t vocab_size, uint32_t max_context,
    uint32_t policy_concurrency, lie_qwen_snapshot_host_view *out,
    lie_error *error) {
    if (!payload || !out || payload_bytes < sizeof(lie_qwen_snapshot_header))
        return fail(error, "session snapshot is truncated");
    lie_qwen_snapshot_header header;
    memcpy(&header, payload, sizeof(header));
    if (memcmp(header.magic, magic, sizeof(magic)) != 0 ||
        header.version != LIE_QWEN_SNAPSHOT_VERSION)
        return fail(error, "session snapshot format is not supported");
    size_t host_bytes = 0;
    if (header.vocab_size != vocab_size || !header.token_count ||
        header.token_count > max_context ||
        header.policy_concurrency != policy_concurrency ||
        lie_qwen_snapshot_host_size(header.token_count, header.vocab_size,
            header.image_identity_bytes, &host_bytes, error) != LIE_OK ||
        host_bytes > payload_bytes ||
        header.executor_bytes != payload_bytes - host_bytes)
        return fail(error, "session snapshot does not fit this session");
    lie_qwen_snapshot_host_view view = {0};
    view.header = header;
    view.host_bytes = host_bytes;
    const uint8_t *cursor = payload + sizeof(header);
    view.image_identity = cursor;
    cursor += header.image_identity_bytes;
    view.tokens = cursor;
    cursor += (size_t)header.token_count * sizeof(int32_t);
    view.logits = cursor;
    cursor += (size_t)header.vocab_size * sizeof(float);
    view.executor = cursor;
    *out = view;
    return LIE_OK;
}
