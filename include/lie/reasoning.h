/* SPDX-License-Identifier: MIT */
#ifndef LIE_REASONING_H
#define LIE_REASONING_H
#include <stdbool.h>
#include <stddef.h>
#include "lie/executor.h"
#include "lie/reasoning_format.h"
#define LIE_REASONING_DECODER_ABI 2u
/* Parse the protocol's named effort levels. "none" returns DEFAULT effort;
 * the caller also selects THINKING_OFF. Invalid input preserves the output. */
lie_status lie_reasoning_effort_parse(const char *, lie_reasoning_effort *);
/* Set mode and effort together. History and token budget keep their values. */
lie_status lie_reasoning_set_effort(lie_reasoning_options *, const char *);
/* The model renderer opens reasoning in the prepared prompt. Only the first
 * declared marker closes it; subsequent literal markers belong to the answer.
 * Input bytes may split anywhere, including within a UTF-8 closing marker. */
typedef struct {
  bool active;
  char pending[LIE_REASONING_MARKER_BYTES];
  char close_marker[LIE_REASONING_MARKER_BYTES];
  size_t pending_bytes, close_bytes;
} lie_reasoning_decoder;
/* Format strings are copied. Refusal preserves the destination. Non-thinking
 * decoding accepts NULL and never interprets marker-looking answer text. */
bool lie_reasoning_decoder_init_format(lie_reasoning_decoder *, bool thinking,
                                 const lie_reasoning_format *);
/* Outputs may be NULL for physical-token accounting. Otherwise each has
 * capacity >= input bytes + close_bytes; buffers must not overlap. */
bool lie_reasoning_feed(lie_reasoning_decoder *, const char *, size_t,
                        bool final, char *thought, char *answer,
                        size_t capacity, size_t *thought_bytes,
                        size_t *answer_bytes);
#endif
