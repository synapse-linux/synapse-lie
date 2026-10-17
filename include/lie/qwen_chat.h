/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_CHAT_H
#define LIE_QWEN_CHAT_H
#include "lie/executor.h"
#include "lie/prompt.h"
#include "lie/tool_syntax.h"
#include "lie/tool_format.h"
#include "lie/vision.h"
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_QWEN_CHAT_ABI 2u
typedef struct {
    uint32_t abi_version, struct_bytes, context_tokens;
    lie_tool_format tool_format;
} lie_qwen_chat_options;
void lie_qwen_chat_options_init(lie_qwen_chat_options *);
/* Immutable model-specific reasoning close and answer separator. Providers
 * tokenize this exact text; the core consumes their complete physical IDs. */
const char *lie_qwen_reasoning_close_text(void);
const lie_reasoning_format *lie_qwen_reasoning_format(void);
/* Declared native syntax for shared formatting and grammar policy. */
const lie_tool_syntax *lie_qwen_tool_syntax(void);
/* Native Qwen text rendering with explicit reasoning and history controls.
 * Normalized messages/tools are borrowed, unchanged and bounded independently
 * of transport. System messages are stably hoisted before tool correlation;
 * original message/detail/media indices remain intact. AUTO shares the tool
 * format selector with the sampler; JSON is the explicit compatibility format.
 * No tokenizer, model forward or Jinja VM.
 * Output storage must not overlap any input or the required/error destinations.
 * Success writes exact bytes and a trailing NUL, excluded from required.
 * BUFFER_SMALL updates required only. Other refusals preserve output/required.
 * Inputs must remain immutable throughout both bounded formatting passes.
 * Images use the separate image-aware render entry point below. */
lie_status lie_qwen_chat_render(const lie_chat_template *,
    const lie_qwen_chat_options *, char *output, size_t capacity,
    size_t *required, lie_error *);
/* Same exact rendered bytes plus ordered literal-content spans. Includes
 * system/user/assistant text, retained reasoning, tool results, definitions,
 * names and argument values. Template delimiters/instructions are framing.
 * BUFFER_SMALL publishes both required sizes without modifying either buffer;
 * other refusals preserve buffers/counts. Span storage follows the prompt
 * contract and does not borrow message input. The legacy render call keeps
 * its byte-only ABI; providers should use this entry point before tokenizing. */
lie_status lie_qwen_chat_render_spans(const lie_chat_template *,
    const lie_qwen_chat_options *, char *output, size_t capacity,
    size_t *required, lie_prompt_span *, size_t span_capacity,
    size_t *span_required, lie_error *);
/* Image-aware rendering for the same Qwen template. Image offsets point at
 * the first byte of each <|image_pad|> marker, in image-input order. The
 * stable boundary precedes the mutable assistant suffix. BUFFER_SMALL
 * publishes required byte/offset counts only; other refusals preserve all
 * output buffers and counts. This is formatting, not image decode or forward. */
lie_status lie_qwen_chat_render_vision(const lie_chat_template *,
    const lie_qwen_chat_options *, const lie_image_input *, size_t image_count,
    bool add_vision_id, char *output, size_t capacity, size_t *required,
    size_t *image_offsets, size_t offset_capacity, size_t *offset_required,
    size_t *stable_prefix_bytes, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
