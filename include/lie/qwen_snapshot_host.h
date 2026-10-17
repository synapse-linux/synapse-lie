/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_SNAPSHOT_HOST_H
#define LIE_QWEN_SNAPSHOT_HOST_H
#include "lie/status.h"
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

enum { LIE_QWEN_SNAPSHOT_VERSION = 14, LIE_QWEN_DRAFT_POLICY_BYTES = 76 };
/* Version 14 is a native-endian, native-layout payload. Preserve its byte
 * layout until a separately versioned portable format is qualified. */
typedef struct {
    uint8_t magic[8];
    uint32_t version, vocab_size, token_count, hidden_rows;
    uint64_t executor_bytes;
    uint8_t draft_policy[LIE_QWEN_DRAFT_POLICY_BYTES];
    uint32_t image_identity_bytes, policy_concurrency, reserved;
} lie_qwen_snapshot_header;

typedef struct {
    lie_qwen_snapshot_header header;
    const uint8_t *image_identity, *tokens, *logits, *executor;
    size_t host_bytes;
} lie_qwen_snapshot_host_view;

lie_status lie_qwen_snapshot_host_size(uint32_t token_count,
    uint32_t vocab_size, size_t image_identity_bytes, size_t *out,
    lie_error *error);
lie_status lie_qwen_snapshot_host_pack(uint8_t *payload, size_t payload_bytes,
    const lie_qwen_snapshot_header *header, const uint8_t *image_identity,
    const int32_t *tokens, const float *logits, size_t *executor_offset,
    lie_error *error);
lie_status lie_qwen_snapshot_host_parse(const uint8_t *payload,
    size_t payload_bytes, uint32_t vocab_size, uint32_t max_context,
    uint32_t policy_concurrency, lie_qwen_snapshot_host_view *out,
    lie_error *error);

#ifdef __cplusplus
}
#endif
#endif
