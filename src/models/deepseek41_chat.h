/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_CHAT_INTERNAL_H
#define LIE_DEEPSEEK41_CHAT_INTERNAL_H
#include "lie/deepseek41_tokenizer.h"
#include "lie/executor.h"

lie_status lie_deepseek41_chat_tokens(const lie_deepseek41_tokenizer *,
    const lie_chat_template *, int32_t *, size_t capacity, size_t *required, lie_error *);
#endif
