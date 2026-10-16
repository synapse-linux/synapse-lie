/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_INDEXER_H
#define LIE_QWEN_INDEXER_H
#include "lie/qwen_launch.h"
#include <stdbool.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    lie_qwen_launch_grid score,mark;
    bool noop;
} lie_qwen_indexer_plan;
/* Indexer queries/scores are F32; pooled keys are F16. No implicit narrowing,
 * sorting change or mask compaction. Failure leaves output unchanged. */
bool lie_qwen_indexer_pool_plan(uint32_t grid_blocks,uint32_t ratio,
    uint32_t dim,uint32_t rotary,uint32_t capacity,lie_qwen_indexer_plan *out);
bool lie_qwen_indexer_select_plan(uint32_t rows,uint32_t heads,uint32_t dim,
    uint32_t ratio,uint32_t mask_words,uint32_t max_blocks,lie_qwen_indexer_plan *out);
#ifdef __cplusplus
}
#endif
#endif
