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
enum { LIE_QWEN_INDEXER_NATIVE_ORDERED_MAX_BLOCKS = 16896 };
/* Indexer queries/scores are F32; pooled keys are F16. No implicit narrowing,
 * sorting change or mask compaction. Failure leaves output unchanged. */
bool lie_qwen_indexer_pool_plan(uint32_t grid_blocks,uint32_t ratio,
    uint32_t dim,uint32_t rotary,uint32_t capacity,lie_qwen_indexer_plan *out);
bool lie_qwen_indexer_select_plan(uint32_t rows,uint32_t heads,uint32_t dim,
    uint32_t ratio,uint32_t mask_words,uint32_t max_blocks,lie_qwen_indexer_plan *out);

typedef struct {
    uint32_t rows, first_token, start_pos, heads, dim, ratio, budget, mask_words, max_blocks;
    size_t score_capacity_words;
    bool ordinary_decode;
} lie_qwen_indexer_partition_request;

typedef struct {
    lie_qwen_launch_grid score, partitions, merge;
    uint32_t mask_words, max_blocks;
    size_t keys_offset, ids_offset, scratch_end;
    bool publish_ordered, publish_word_scan;
} lie_qwen_indexer_partition_plan;

/* The partition selector borrows two disjoint word spans after the score row.
 * The executor owns the entire allocation through the end of selection. */
bool lie_qwen_indexer_partition_plan_make(const lie_qwen_indexer_partition_request *,
                                          lie_qwen_indexer_partition_plan *);
uint64_t lie_qwen_indexer_partition_graph_key(uint64_t trunk, bool partitioned);
uint64_t lie_qwen_indexer_partition_capture_key(uint64_t trunk, const lie_qwen_indexer_partition_plan *);
#ifdef __cplusplus
}
#endif
#endif
