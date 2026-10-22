/* SPDX-License-Identifier: MIT */
#include "indexer-query-pair.h"
#include <stdint.h>
bool lie_indexer_pair_plan_make(const lie_indexer_pair_binding *b,
                              lie_qwen_indexer_plan *out) {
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
    p.score.x=(b->rows+1)/2;
    *out=p;
    return true;
}
