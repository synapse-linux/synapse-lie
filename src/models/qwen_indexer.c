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
