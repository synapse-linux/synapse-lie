/* SPDX-License-Identifier: MIT */
#include "lie/qwen_indexer_pair.h"
#include <stdint.h>

static bool plan_make(const lie_qwen_indexer_pair_binding *b,
                      lie_qwen_indexer_plan *out, uint32_t queries_per_group) {
    if (!b || !out || b->rows < 2 || b->rows > 1024 ||
        b->max_blocks > 65600 || !b->budget || b->budget > b->max_blocks ||
        !b->ratio || b->ratio > 16 || b->first_token > UINT32_MAX-b->rows)
        return false;
    lie_qwen_indexer_plan p;
    if (!lie_qwen_indexer_select_plan(b->rows,4,128,b->ratio,b->mask_words,
                                     b->max_blocks,&p)) return false;
    const void *ptr[]={b->query,b->keys,b->mask,b->scores,b->position};
    const size_t bytes[]={b->query_bytes,b->key_bytes,b->mask_bytes,b->score_bytes,4};
    const size_t need[]={(size_t)b->rows*4*128*4,(size_t)b->max_blocks*128*2,
        (size_t)b->rows*b->mask_words*4,(size_t)b->rows*b->max_blocks*4,4};
    const size_t alignment[]={4,2,4,4,4};
    for (size_t i=0;i<5;++i) {
        const uintptr_t at=(uintptr_t)ptr[i];
        if (!ptr[i] || at%alignment[i] || bytes[i]<need[i] ||
            at>UINTPTR_MAX-bytes[i]) return false;
        for (size_t j=0;j<i;++j) {
            const uintptr_t prev=(uintptr_t)ptr[j];
            if (!(at+bytes[i]<=prev || prev+bytes[j]<=at)) return false;
        }
    }
    p.score.x=(b->rows+queries_per_group-1)/queries_per_group;
    *out=p;
    return true;
}

bool lie_qwen_indexer_pair_plan_make(const lie_qwen_indexer_pair_binding *b,
                                   lie_qwen_indexer_plan *out) {
    return plan_make(b,out,2);
}

bool lie_qwen_indexer_float_carry_plan_make(const lie_qwen_indexer_pair_binding *b,
                                           lie_qwen_indexer_plan *out) {
    return plan_make(b,out,4);
}

static bool select_through(const lie_qwen_indexer_pair_request *r, uint32_t maximum) {
    if (!r || !r->enabled || !r->qualified_target ||
        !r->ordinary_prefill || r->captured || r->batch_rows != 2048 ||
        r->rows != 512 || r->first_token >= r->batch_rows ||
        r->rows > r->batch_rows-r->first_token || r->heads != 4 ||
        r->dim != 128 || r->ratio != 4 || r->budget != 512 ||
        r->mask_words != 2050 || r->max_blocks != 65600) return false;
    const uint64_t end=(uint64_t)r->start+r->batch_rows;
    return end >= 8192 && end <= maximum;
}

bool lie_qwen_indexer_pair_select(const lie_qwen_indexer_pair_request *r) {
    return select_through(r,32768);
}

bool lie_qwen_indexer_float_carry_select(const lie_qwen_indexer_pair_request *r) {
    return select_through(r,262144);
}
