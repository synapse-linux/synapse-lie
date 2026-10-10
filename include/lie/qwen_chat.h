/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_CHAT_H
#define LIE_QWEN_CHAT_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_QWEN_CHAT_ABI 1u
typedef struct {
    uint32_t abi_version, struct_bytes, context_tokens;
} lie_qwen_chat_options;
void lie_qwen_chat_options_init(lie_qwen_chat_options *);
/* Immutable model-specific reasoning close and answer separator. Providers
 * tokenize this exact text; the core consumes their complete physical IDs. */
const char *lie_qwen_reasoning_close_text(void);
const lie_reasoning_format *lie_qwen_reasoning_format(void);
/* Native Qwen text rendering with explicit reasoning and history controls.
 * Normalized messages/tools are borrowed, unchanged and bounded independently
 * of transport. System messages are stably hoisted before tool correlation;
 * original message/detail/media indices remain intact. Strict tools retain
 * the existing JSON syntax guidance. No tokenizer, model forward or Jinja VM.
 * Output storage must not overlap any input or the required/error destinations.
 * Success writes exact bytes and a trailing NUL, excluded from required.
 * BUFFER_SMALL updates required only. Other refusals preserve output/required.
 * Inputs must remain immutable throughout both bounded formatting passes.
 * Images use their separate provider path for now. */
lie_status lie_qwen_chat_render(const lie_chat_template *,
    const lie_qwen_chat_options *, char *output, size_t capacity,
    size_t *required, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
