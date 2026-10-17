/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_VISION_PROMPT_SCOPE_H
#define LIE_QWEN_VISION_PROMPT_SCOPE_H
#include "lie/qwen_vision_layout.h"
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Request-owned image identities. RGB buffers remain borrowed by the
 * numerical encoder; this owner retains only immutable placement and hashes. */
typedef struct lie_qwen_vision_prompt_scope lie_qwen_vision_prompt_scope;
lie_status lie_qwen_vision_prompt_scope_open(lie_qwen_vision_prompt_scope **,
                                             lie_error *);
lie_status lie_qwen_vision_prompt_scope_append(lie_qwen_vision_prompt_scope *,
    lie_qwen_image_grid, const uint8_t prefix_identity[32], lie_error *);
lie_status lie_qwen_vision_prompt_scope_complete(lie_qwen_vision_prompt_scope *,
    const uint8_t full_identity[32], lie_error *);
/* Empty prefix has no image identity. Returned bytes borrow the owner. */
lie_status lie_qwen_vision_prompt_scope_prefix(
    const lie_qwen_vision_prompt_scope *, size_t token_count,
    const uint8_t **identity, size_t *bytes, lie_error *);
lie_status lie_qwen_vision_prompt_scope_full(
    const lie_qwen_vision_prompt_scope *, const uint8_t **identity,
    size_t *bytes, lie_error *);
void lie_qwen_vision_prompt_scope_close(lie_qwen_vision_prompt_scope **);

#ifdef __cplusplus
}
#endif
#endif
