/* SPDX-License-Identifier: MIT */
#ifndef LIE_MODELS_QWEN35_SPLIT_H
#define LIE_MODELS_QWEN35_SPLIT_H
#include "lie/qwen_tokenizer.h"
#include <stddef.h>

/* One ordinary (non-special) span. Owns normalized UTF-8 and piece offsets;
 * offsets[0] is zero and offsets[count] is bytes. No model access. */
typedef struct {
    char *text;
    size_t bytes, count, *offsets;
} lie_qwen35_pieces;

lie_status lie_qwen35_split(const char *text, size_t bytes,
                           lie_qwen35_pieces *out);
void lie_qwen35_pieces_close(lie_qwen35_pieces *pieces);
#endif
