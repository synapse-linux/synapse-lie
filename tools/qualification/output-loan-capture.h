/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_OUTPUT_LOAN_CAPTURE_H
#define LIE_QUALIFICATION_OUTPUT_LOAN_CAPTURE_H
#include "lie/hip_qwen_f16_projection.h"
/* Private C1 metadata diagnostic. Pointers/stream remain opaque borrowed
 * values; no allocation, GPU read, event, synchronization or CPU forward.
 * A link wrapper observes exactly one native enqueue before writing a bounded
 * line to the existing child stderr. Not a production concurrency contract. */
enum { LIE_OUTPUT_LOAN_BYTES = 768, LIE_OUTPUT_LOAN_EVENTS = 144 };
size_t lie_output_loan_format(char *, size_t, uint32_t sequence,
    const void *, const void *, const float *, size_t, size_t, size_t, void *);
#endif
