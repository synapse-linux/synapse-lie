/* SPDX-License-Identifier: MIT */
#ifndef LIE_REASONING_H
#define LIE_REASONING_H
#include <stdbool.h>
#include <stddef.h>
/* Qwen framing: <think> is in the prepared prompt. Only the first </think>
 * closes reasoning; subsequent literal tags belong to the answer. Bytes are
 * borrowed and may split anywhere, including within the closing marker. */
typedef struct {
  bool active;
  char pending[8];
  size_t pending_bytes;
} lie_reasoning_decoder;
void lie_reasoning_decoder_init(lie_reasoning_decoder *, bool thinking);
/* Outputs may be NULL for physical-token accounting. Otherwise each has
 * capacity >= input bytes + 8 and must not overlap input or each other. */
bool lie_reasoning_feed(lie_reasoning_decoder *, const char *, size_t,
                        bool final, char *thought, char *answer,
                        size_t capacity, size_t *thought_bytes,
                        size_t *answer_bytes);
#endif
