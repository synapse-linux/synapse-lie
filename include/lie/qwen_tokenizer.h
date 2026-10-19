/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_TOKENIZER_H
#define LIE_QWEN_TOKENIZER_H
#include "lie/gguf.h"
#include "lie/prompt.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_qwen_tokenizer lie_qwen_tokenizer;
#define LIE_QWEN_TOKENIZER_MAX_INPUT_BYTES (4u * LIE_CHAT_BODY_BYTES)
/* Copies qwen35 GGUF vocabulary metadata. No tensor payload or GPU access. */
lie_status lie_qwen_tokenizer_open(const lie_gguf_catalog *, lie_qwen_tokenizer **,
                                  lie_error *);
void lie_qwen_tokenizer_close(lie_qwen_tokenizer **);
/* Number of physical vocabulary IDs copied from the admitted GGUF catalog. */
uint32_t lie_qwen_tokenizer_vocab_size(const lie_qwen_tokenizer *);
/* EOS metadata ID. -1 means absent, invalid or outside the physical int32 ID
 * range used by the executor. The stop predicate can also accept endoftext. */
int32_t lie_qwen_tokenizer_eos_id(const lie_qwen_tokenizer *);
/* Caller decides whether an already-rendered span may recognize model special
 * markers. No automatic BOS/EOS. Small buffers receive only the required
 * count and no partial output. Input is bounded at 32 MiB. The adapter also
 * applies this bound to rendered chat before allocating its output buffer. */
lie_status lie_qwen_tokenize(const lie_qwen_tokenizer *, const char *, size_t,
                            int special, int32_t *, size_t, size_t *, lie_error *);
/* One-pass owned result for consumers that need the complete token sequence.
 * On success the caller owns *out and releases it with the matching function.
 * An empty input returns NULL and zero; failure leaves both outputs unchanged
 * except that count is reset to zero. The destination must initially be NULL. */
lie_status lie_qwen_tokenize_alloc(const lie_qwen_tokenizer *, const char *, size_t,
                                  int special, int32_t **out, size_t *count,
                                  lie_error *);
void lie_qwen_token_ids_free(int32_t **);
/* Decode one vocabulary ID to its raw output bytes, including special tokens.
 * A short destination reports the required size without a partial write. */
lie_status lie_qwen_token_text(const lie_qwen_tokenizer *, int32_t,
                               char *, size_t, size_t *, lie_error *);
/* Matches the Qwen tokenizer's EOS and end-of-text stop policy. Invalid IDs
 * are not stop tokens; callers validate model vocabulary bounds separately. */
bool lie_qwen_token_is_stop(const lie_qwen_tokenizer *, int32_t);
bool lie_qwen_token_is_control(const lie_qwen_tokenizer *, int32_t);
/* Preserve the existing literal-content plan. Vocabulary spellings are owned
 * by the tokenizer; callers supply only rendered text and content boundaries.
 * No BOS/EOS or control recognition is added to literal user/tool spans. */
lie_status lie_qwen_tokenize_prompt(const lie_qwen_tokenizer *, const char *, size_t,
    const lie_prompt_span *, size_t, size_t begin, size_t end,
    int32_t *, size_t, size_t *, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
