/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_TOKENIZER_H
#define LIE_DEEPSEEK41_TOKENIZER_H
#include "lie/gguf.h"
#include "lie/prompt.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct lie_deepseek41_tokenizer lie_deepseek41_tokenizer;
#define LIE_DEEPSEEK41_TOKENIZER_ABI 1u
#define LIE_DEEPSEEK41_TOKENIZER_MAX_INPUT_BYTES (4u * 8u * 1024u * 1024u)
#define LIE_DEEPSEEK41_TOKENIZER_MAX_PIECE_BYTES (64u * 1024u)
#define LIE_DEEPSEEK41_CHAT_PROMPT_MAX_BYTES (8u * 1024u * 1024u)
#define LIE_DEEPSEEK41_CHAT_MAX_MESSAGES 4096u
typedef enum {
    LIE_DEEPSEEK41_TOKEN_BOS = 0,
    LIE_DEEPSEEK41_TOKEN_EOS,
    LIE_DEEPSEEK41_TOKEN_USER,
    LIE_DEEPSEEK41_TOKEN_ASSISTANT,
    LIE_DEEPSEEK41_TOKEN_THINK_START,
    LIE_DEEPSEEK41_TOKEN_THINK_END,
    LIE_DEEPSEEK41_TOKEN_DSML,
    LIE_DEEPSEEK41_TOKEN_SYSTEM,
    LIE_DEEPSEEK41_TOKEN_SPECIAL_COUNT
} lie_deepseek41_special_token;
typedef enum {
    LIE_DEEPSEEK41_CHAT_SYSTEM = 0,
    LIE_DEEPSEEK41_CHAT_DEVELOPER,
    LIE_DEEPSEEK41_CHAT_USER,
    LIE_DEEPSEEK41_CHAT_ASSISTANT,
    LIE_DEEPSEEK41_CHAT_TOOL,
    LIE_DEEPSEEK41_CHAT_FUNCTION
} lie_deepseek41_chat_role;
typedef struct {
    lie_deepseek41_chat_role role;
    const char *content;
    size_t content_bytes;
} lie_deepseek41_chat_message;

/* Copies the GPT-2 byte alphabet vocabulary from a pinned, bounded GGUF file.
 * expected_vocabulary must come from the already admitted V4.1 config;
 * memory_budget prices this owner's metadata-derived tables, not the GGUF
 * file header or per-call scratch. The file may close after success. Requires
 * tokenizer.ggml.model=gpt2 and tokenizer.ggml.pre=joyai-llm. No payload or
 * device access. On failure, *out is unchanged. */
lie_status lie_deepseek41_tokenizer_open(const lie_gguf_file *,
    uint32_t expected_vocabulary, uint64_t memory_budget,
    lie_deepseek41_tokenizer **out, lie_error *);
void lie_deepseek41_tokenizer_close(lie_deepseek41_tokenizer **);
uint32_t lie_deepseek41_tokenizer_vocab_size(const lie_deepseek41_tokenizer *);
int32_t lie_deepseek41_tokenizer_special_id(const lie_deepseek41_tokenizer *,
    lie_deepseek41_special_token);
int32_t lie_deepseek41_tokenizer_eos_id(const lie_deepseek41_tokenizer *);
bool lie_deepseek41_tokenizer_is_stop(const lie_deepseek41_tokenizer *, int32_t);
bool lie_deepseek41_tokenizer_is_control(const lie_deepseek41_tokenizer *, int32_t);

/* Tokenizes ordinary text or already-rendered chat. special=1 recognizes the
 * pinned V4.1 control spellings as their vocabulary IDs; special=0
 * treats them as literal UTF-8 input. Output publication is all-or-nothing;
 * sizing calls may pass NULL/0. Input is bounded at 32 MiB and one JoyAI
 * pre-tokenized piece at 64 KiB to bound ranked-BPE scratch. */
lie_status lie_deepseek41_tokenize(const lie_deepseek41_tokenizer *,
    const char *text, size_t bytes, int special, int32_t *out,
    size_t capacity, size_t *required, lie_error *);
lie_status lie_deepseek41_tokenize_alloc(const lie_deepseek41_tokenizer *,
    const char *text, size_t bytes, int special, int32_t **out,
    size_t *count, lie_error *);
/* Encodes the pinned basic chat prefix: BOS, optional system text, USER,
 * user text, ASSISTANT, THINK_END. System/user strings are ordinary text
 * (embedded control spellings are not parsed). Combined text is capped at
 * 8 MiB. Publication is all-or-nothing; sizing calls may pass NULL/0. */
lie_status lie_deepseek41_tokenize_chat_prompt(const lie_deepseek41_tokenizer *,
    const char *system, size_t system_bytes, const char *user, size_t user_bytes,
    int32_t *out, size_t capacity, size_t *required, lie_error *);
/* Encodes one append-only message fragment: system/developer text is raw;
 * user is USER+text; assistant is ASSISTANT+[THINK_END unless content begins
 * with <think> or </think>]+text; tool/function is USER+"Tool: "+text.
 * No BOS, EOS or separator is added. Text is ordinary JoyAI BPE content.
 * Combined input is capped at 8 MiB; output/count must be disjoint and output
 * is unchanged on refusal. A tool/function role serializes text only; it does
 * not invoke a tool. */
lie_status lie_deepseek41_tokenize_chat_message(const lie_deepseek41_tokenizer *,
    lie_deepseek41_chat_role role, const char *content, size_t content_bytes,
    int32_t *out, size_t capacity, size_t *required, lie_error *);
/* Encodes a bounded ordered message list as BOS + fragments, optionally
 * followed by ASSISTANT,THINK_END. At most 4096 messages and 8 MiB total
 * content are accepted. Inputs and output/count must be disjoint and immutable
 * for the call. Publication is transactional; sizing calls may pass NULL/0. */
lie_status lie_deepseek41_tokenize_chat_sequence(const lie_deepseek41_tokenizer *,
    const lie_deepseek41_chat_message *messages, size_t message_count,
    int append_assistant_prefix, int32_t *out, size_t capacity,
    size_t *required, lie_error *);
/* Bridges the shared model-neutral literal-content planner to this vocabulary.
 * Framing segments may recognize control spellings; literal user/tool spans
 * are protected only when they contain a whole control spelling. */
lie_status lie_deepseek41_tokenize_prompt(const lie_deepseek41_tokenizer *,
    const char *text, size_t bytes, const lie_prompt_span *content,
    size_t content_count, size_t begin, size_t end,
    int32_t *out, size_t capacity, size_t *required, lie_error *);
void lie_deepseek41_token_ids_free(int32_t **);
/* Decodes one token to raw bytes; fullwidth-bar control spellings are literal.
 * A short output reports its required size without partial writes. */
lie_status lie_deepseek41_token_text(const lie_deepseek41_tokenizer *,
    int32_t token, char *out, size_t capacity, size_t *required, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
