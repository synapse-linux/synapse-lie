/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_GGUF_TOKENIZER_H
#define LIE_QWEN_GGUF_TOKENIZER_H
#include "lie/gguf.h"
#include "lie/prompt.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_qwen_gguf_tokenizer lie_qwen_gguf_tokenizer;
/* Immutable Qwen35 byte BPE vocabulary; GGUF must outlive the tokenizer.
 * Copies only indices. No model payload, Python process or GPU operation. */
lie_status lie_qwen_gguf_tokenizer_create(const lie_gguf_file *,uint64_t host_budget,
    lie_qwen_gguf_tokenizer **,lie_error *);
void lie_qwen_gguf_tokenizer_close(lie_qwen_gguf_tokenizer **);
/* Framing=0 encodes literal content (including text spelling control tokens).
 * Framing=1 recognizes model control tokens, for trusted template spans only.
 * Counted UTF8 input may contain NUL. BUFFER_SMALL reports required token count
 * without modifying output. Temporary work is bounded by host_budget. */
lie_status lie_qwen_gguf_tokenizer_encode(const lie_qwen_gguf_tokenizer *,
    const char *,size_t,uint32_t framing,int32_t *,size_t,size_t *,lie_error *);
/* Shared prompt policy preserves ordinary BPE joins and encodes user-supplied
 * control spellings literally. Uses the vocabulary's complete control list. */
lie_status lie_qwen_gguf_tokenizer_prompt(const lie_qwen_gguf_tokenizer *,
    const char *,size_t,const lie_prompt_span *,size_t,int32_t *,size_t,size_t *,lie_error *);
/* A single token's raw bytes; partial UTF8 must be joined by the stream owner. */
lie_status lie_qwen_gguf_tokenizer_piece(const lie_qwen_gguf_tokenizer *,int32_t,
    char *,size_t,size_t *,lie_error *);
lie_status lie_qwen_gguf_tokenizer_flags(const lie_qwen_gguf_tokenizer *,int32_t,
    uint32_t *control,uint32_t *stop,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
