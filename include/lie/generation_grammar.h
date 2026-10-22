/* SPDX-License-Identifier: MIT */
#ifndef LIE_GENERATION_GRAMMAR_H
#define LIE_GENERATION_GRAMMAR_H
#include "lie/executor.h"
#include "lie/grammar_vocabulary.h"
#include "lie/tool_syntax.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_generation_grammar lie_generation_grammar;
/* Owned C17 schema/composition/state binding. Model/device independent. Uses
 * JSON tool syntax when syntax is NULL; otherwise the shared format decision
 * may select native parameters for representable strict tools. Non-strict
 * tools constrain JSON syntax and names, leaving argument schema to clients.
 * reasoning_close is the model's close marker when thinking is enabled.
 * Inputs are borrowed only during create. All retained programs, predicates,
 * states and mask-cache payloads have the supplied aggregate byte ceiling.
 * No model forward, numerical sampler, token repair or global mutable state. */
lie_status lie_generation_grammar_create(const lie_generation_constraints *,
    const lie_tool_syntax *,const char *reasoning_close,size_t budget_bytes,
    lie_generation_grammar **,lie_error *);
void lie_generation_grammar_close(lie_generation_grammar **);
/* Vocabulary is an immutable model-owned loan. The returned byte mask is a
 * private cache loan valid until the next call/close. Failures publish nothing.
 * Only accept advances grammar: preparing a mask never accepts a token. */
lie_status lie_generation_grammar_mask(lie_generation_grammar *,
    const lie_grammar_vocabulary *,const uint8_t **,size_t *,lie_error *);
lie_status lie_generation_grammar_accept(lie_generation_grammar *,
    const lie_grammar_vocabulary *,uint32_t token,lie_error *);
size_t lie_generation_grammar_bytes(const lie_generation_grammar *);
#ifdef __cplusplus
}
#endif
#endif
