/* SPDX-License-Identifier: MIT */
#include "lie/qwen_indexer.h"
bool lie_qwen_indexer_pool_plan(uint32_t grid_blocks,uint32_t ratio,
        uint32_t dim,uint32_t rotary,uint32_t capacity,lie_qwen_indexer_plan *out) {
    if(!out)return false;
    lie_qwen_indexer_plan p={0};p.noop=grid_blocks==0;
    if(!p.noop&&(!ratio||!dim||dim>256||rotary>dim||rotary%2||!capacity||(capacity&(capacity-1))))return false;
    p.score=(lie_qwen_launch_grid){grid_blocks,1,1,256};*out=p;return true;
}
bool lie_qwen_indexer_select_plan(uint32_t rows,uint32_t heads,uint32_t dim,
        uint32_t ratio,uint32_t mask_words,uint32_t max_blocks,lie_qwen_indexer_plan *out) {
    if(!out||!rows||heads!=4||dim!=128||!ratio||!max_blocks||
       mask_words<((uint64_t)max_blocks+31)/32||
       (uint64_t)rows*max_blocks>SIZE_MAX/4||(uint64_t)rows*mask_words>SIZE_MAX/4)return false;
    lie_qwen_indexer_plan p={0};
    p.score=(lie_qwen_launch_grid){rows,(uint32_t)(((uint64_t)max_blocks+255)/256),1,256};
    p.mark=(lie_qwen_launch_grid){rows,1,1,256};*out=p;return true;
}

enum {
    PARTS = 17,
    PART_BLOCKS = 4096,
    FIRST_LIVE_BLOCKS = 24576,
    BUDGET = 512,
    SLOT_WORDS = PARTS * BUDGET,
    THREADS = 256,
};

bool lie_qwen_indexer_partition_plan_make(const lie_qwen_indexer_partition_request *r, lie_qwen_indexer_partition_plan *out) {
    if (!r || !out || !r->ordinary_decode || r->rows != 1 || r->first_token != 0 ||
        r->ratio != 4 || r->budget != BUDGET || r->max_blocks % 4)
        return false;
    const uint64_t complete = ((uint64_t)r->start_pos + 1) / r->ratio;
    if (complete < FIRST_LIVE_BLOCKS || complete > PARTS * PART_BLOCKS || complete > r->max_blocks)
        return false;
    const size_t scores = r->max_blocks;
    if (scores > r->score_capacity_words || r->score_capacity_words - scores < 2 * SLOT_WORDS)
        return false;
    lie_qwen_indexer_plan native;
    if (!lie_qwen_indexer_select_plan(r->rows, r->heads, r->dim, r->ratio,
                                      r->mask_words, r->max_blocks, &native))
        return false;
    *out = (lie_qwen_indexer_partition_plan){
        .score = native.score,
        .partitions = {PARTS, 1, 1, THREADS},
        .merge = native.mark,
        .mask_words = r->mask_words,
        .max_blocks = r->max_blocks,
        .keys_offset = scores,
        .ids_offset = scores + SLOT_WORDS,
        .scratch_end = scores + 2 * SLOT_WORDS,
    };
    return true;
}

uint64_t lie_qwen_indexer_partition_graph_key(uint64_t trunk, bool partitioned) {
    return partitioned ? trunk | (UINT64_C(1) << 39) : trunk;
}

uint64_t lie_qwen_indexer_partition_capture_key(uint64_t trunk, const lie_qwen_indexer_partition_plan *plan) {
    const uint64_t key = lie_qwen_indexer_partition_graph_key(trunk, plan != NULL);
    return plan && plan->publish_ordered && plan->publish_word_scan ? key | (UINT64_C(1) << 56) : key;
}
