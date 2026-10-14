/* SPDX-License-Identifier: MIT */
#ifndef LIE_REASONING_FORMAT_H
#define LIE_REASONING_FORMAT_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_REASONING_FORMAT_ABI 1u
#define LIE_REASONING_MARKER_BYTES 64u
#define LIE_REASONING_CLOSE_BYTES 256u
/* Immutable model-owned description, copied into each admitted job. Thinking
 * starts in the prepared prompt; the first close_marker ends its reasoning
 * channel. open_text belongs to the renderer. close_text is the COMPLETE
 * forced suffix, including any bytes before/after close_marker. Empty
 * close_text means natural framing only: bounded forced closing is unsupported.
 * No token IDs, HTTP policy, executable template code or borrowed strings. */
typedef struct {
  uint32_t abi_version, struct_bytes, supported;
  char open_text[LIE_REASONING_MARKER_BYTES + 1];
  char close_marker[LIE_REASONING_MARKER_BYTES + 1];
  char close_text[LIE_REASONING_CLOSE_BYTES + 1];
} lie_reasoning_format;
/* Initializes an explicitly unsupported, valid format. */
void lie_reasoning_format_init(lie_reasoning_format *);
bool lie_reasoning_format_valid(const lie_reasoning_format *);
#ifdef __cplusplus
}
#endif
#endif
