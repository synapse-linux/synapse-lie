/* SPDX-License-Identifier: MIT */
#ifndef LIE_GLM53_TOKENIZER_H
#define LIE_GLM53_TOKENIZER_H
#include "lie/gguf.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_glm53_tokenizer lie_glm53_tokenizer;
/* Owns its vocabulary and merge tables; the catalog can be closed afterwards.
 * glm4 byte BPE only. No model payload access, rendering or model execution. */
lie_status lie_glm53_tokenizer_open(const lie_gguf_catalog *, lie_glm53_tokenizer **, lie_error *);
void lie_glm53_tokenizer_close(lie_glm53_tokenizer **);
/* No automatic BOS/EOS. Special markers are recognized only when explicitly
 * enabled for an already rendered prompt, never implicitly in user content.
 * UTF-8 input <= 8 MiB. On small output buffers returns the exact requirement
 * without writing a partial result. Independent calls can run concurrently. */
lie_status lie_glm53_tokenize(const lie_glm53_tokenizer *, const char *, size_t,
                            int special, int32_t *, size_t, size_t *, lie_error *);
/* Raw token bytes, possibly including NUL or an incomplete UTF-8 codepoint.
 * No terminator is added. Special markers have their literal spelling. */
lie_status lie_glm53_token_bytes(const lie_glm53_tokenizer *, int32_t,
                               void *, size_t, size_t *, lie_error *);
/* Vocabulary metadata, using the same special-token set as tokenize().
 * Unused tokens refuse; errors leave the destination unchanged. */
lie_status lie_glm53_token_is_control(const lie_glm53_tokenizer *, int32_t,
                                    uint32_t *, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
