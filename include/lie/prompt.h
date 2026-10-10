/* SPDX-License-Identifier: MIT */
#ifndef LIE_PROMPT_H
#define LIE_PROMPT_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_PROMPT_ABI 1u
#define LIE_PROMPT_MAX_SPANS 65536u
#define LIE_PROMPT_MAX_SPECIALS 4096u
#define LIE_PROMPT_MAX_SPECIAL_BYTES 1024u
typedef struct { size_t offset, bytes; } lie_prompt_span;
typedef struct { const char *text; size_t bytes; } lie_prompt_special;
typedef struct {
    uint32_t abi_version, struct_bytes;
    const char *text;
    size_t bytes, begin, end;
    const lie_prompt_span *content;
    size_t content_count;
    const lie_prompt_special *specials;
    size_t special_count;
} lie_prompt_description;
typedef struct {
    size_t offset, bytes;
    bool parse_special;
} lie_prompt_segment;
typedef enum { LIE_PROMPT_OK, LIE_PROMPT_INVALID, LIE_PROMPT_BUFFER_SMALL } lie_prompt_status;
void lie_prompt_description_init(lie_prompt_description *);
/* Model-neutral tokenization plan. Content spans are ordered, nonempty,
 * disjoint byte ranges in the full rendered prompt. Special spellings come
 * from the model vocabulary, not from HTTP or a hardcoded model name.
 * Only a content span containing a whole special spelling inside [begin,end)
 * is encoded literally. Ordinary spans stay joined to framing, preserving BPE
 * merges and unchanged history when a later message contains a literal marker.
 * Segments cover [begin,end) exactly, with absolute offsets. No BOS/EOS is
 * inserted here or between segments. Empty ranges return zero segments.
 * No allocation, tokenizer, model, I/O or retained references. All input must
 * remain immutable for the call and disjoint from output/count. INVALID leaves
 * all destinations unchanged; BUFFER_SMALL writes required only. A sizing call
 * may use NULL/0. Work is bounded by input sizes and the public count/word caps;
 * the vocabulary is trusted model metadata, not client-controlled input. */
lie_prompt_status lie_prompt_plan(const lie_prompt_description *,
    lie_prompt_segment *, size_t capacity, size_t *required);
#ifdef __cplusplus
}
#endif
#endif
