/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_INDEXER_MARK_H
#define LIE_QWEN_INDEXER_MARK_H

#include "lie/qwen_indexer_pair.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Private model qualification, not a normal default. R838 measured the last
 * 512 queries ending at physical262144, using the selected four-query scorer.
 * Do not extend that point to a context interval or the other three subcalls.
 * `requested` is an internal experiment control, independent of the ordinary
 * session/target/shape gate. This function never reads device position state. */
bool lie_qwen_indexer_mark_word_select(const lie_qwen_indexer_pair_request *,
                                       bool requested);

/* Same borrowed binding and four-query F32 score as float_carry, followed by
 * word-owned mask publication. Refused spans enqueue nothing; accepted work
 * retains the caller's sticky stream error and must not retry native work. */
bool lie_hip_qwen_indexer_float_carry_word(
    const lie_qwen_indexer_pair_binding *, void *stream);

#ifdef __cplusplus
}
#endif
#endif
