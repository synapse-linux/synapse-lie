/* SPDX-License-Identifier: MIT */
#ifndef LIE_REASONING_DRAFT_H
#define LIE_REASONING_DRAFT_H

#include <stdbool.h>
#include <stddef.h>

/* Private, per-request state. Scan only decoded reasoning bytes, once per
 * committed physical token. Candidate JSON is bounded and never published. */
typedef struct lie_reasoning_draft lie_reasoning_draft;
lie_reasoning_draft *lie_reasoning_draft_create(void);
size_t lie_reasoning_draft_bytes(void);
void lie_reasoning_draft_token(lie_reasoning_draft *, const char *, size_t);
bool lie_reasoning_draft_single_step(const lie_reasoning_draft *);
bool lie_reasoning_draft_ended(const lie_reasoning_draft *);
bool lie_reasoning_draft_matched(const lie_reasoning_draft *);

#endif
