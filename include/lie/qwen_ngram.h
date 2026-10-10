/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_NGRAM_H
#define LIE_QWEN_NGRAM_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_QWEN_NGRAM_ABI 1u
#define LIE_QWEN_NGRAM_ORDER 8u
#define LIE_QWEN_NGRAM_HEADS 64u
typedef struct {
    uint32_t abi_version, struct_bytes, order, heads_per_order, eos_token;
    uint64_t multipliers[LIE_QWEN_NGRAM_ORDER];
    uint32_t vocab[LIE_QWEN_NGRAM_HEADS], offsets[LIE_QWEN_NGRAM_HEADS];
} lie_qwen_ngram_options;
void lie_qwen_ngram_options_init(lie_qwen_ngram_options *);
/* Immutable planning from physical IDs and newest-first history. Tokens must
 * be nonnegative; negative history and older EOS cut the context. The current
 * token's EOS does not cut its own history. Arithmetic wraps at uint64 exactly.
 * Output rows are [token][head]. Refusal preserves both outputs. History and
 * tail may alias; row storage must be disjoint from inputs and tail. No model
 * mutation, allocation, file access or CPU forward. Caller pins all spans. */
bool lie_qwen_ngram_plan(const lie_qwen_ngram_options *, const int32_t *history,
                         size_t history_count, const int32_t *tokens, size_t count, uint32_t *rows,
                         size_t row_capacity, int32_t *tail, size_t tail_capacity);
#ifdef __cplusplus
}
#endif
#endif
