/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_INDEXER_REUSE_H
#define LIE_QWEN_INDEXER_REUSE_H
#include "lie/qwen_indexer_pair.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef enum {
    LIE_QWEN_INDEXER_REUSE_REFUSED=0,
    LIE_QWEN_INDEXER_REUSE_FOUR=4,
    LIE_QWEN_INDEXER_REUSE_EIGHT=8
} lie_qwen_indexer_reuse;
/* Called only after the existing shared model selector admits ordinary
 * PP2048 at8K..256K. Validate the original borrowed spans exactly once.
 * The private eight-query choice additionally requires the qualified512-row
 * subcall. Other valid bindings retain four-query geometry. Refusal writes
 * nothing; no position contents are read and no GPU work is submitted. */
lie_qwen_indexer_reuse lie_qwen_indexer_reuse_plan_make(
    const lie_qwen_indexer_pair_binding *,bool,lie_qwen_indexer_plan *);
#ifdef __cplusplus
}
#endif
#endif
