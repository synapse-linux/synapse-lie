/* SPDX-License-Identifier: MIT */
/* Policy adaptation from matrixfede/ds4@31a4f814eb0c1c653d5ca1a3ca9e68ffa6aac29e,
 * ds4_cuda.cu::cuda_stream_selected_cache_begin_load. Copyright (c) 2026
 * The ds4.c authors. Retain third_party/ds4-spark-top5/LICENSE.
 * Only ranking is adapted here. Residency, all-hit protection, prefetch and
 * queue/lease lifetime belong to the future LIE cache owner, not this policy. */
#include "lie/expert_stream_plan.h"
#include <stdio.h>

static int ds4_compare(const lie_expert_priority_candidate *a,
                       const lie_expert_priority_candidate *b,const void *context) {
    (void)context;
    return a->used<b->used ? -1 : a->used>b->used ? 1 : 0;
}
const lie_expert_priority_rules *lie_expert_priority_default(void) {
    static const lie_expert_priority_rules rules={
        .abi_version=LIE_EXPERT_PRIORITY_ABI,.struct_bytes=sizeof(rules),
        .version=1,.name="ds4-selected-lru-v1",.compare=ds4_compare
    };
    return &rules;
}
static lie_status fail(lie_error *e,lie_status code,const char *text) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",text);
    return code;
}
lie_status lie_expert_priority_victim(const lie_expert_priority_rules *rules,
    const lie_expert_priority_slot *slots,uint32_t count,uint32_t *out,lie_error *e) {
    if(!rules)rules=lie_expert_priority_default();
    if(!slots || !out || !count || count>LIE_EXPERT_PRIORITY_MAX_SLOTS ||
       rules->abi_version!=LIE_EXPERT_PRIORITY_ABI || rules->struct_bytes!=sizeof(*rules) ||
       !rules->version || !rules->name || !rules->name[0] || !rules->compare)
        return fail(e,LIE_INVALID,"Invalid expert cache priority contract");
    /* Validate the entire snapshot before calling a replacement policy. */
    for(uint32_t i=0;i<count;++i)if(slots[i].eligible>1)
        return fail(e,LIE_INVALID,"Invalid expert cache eviction eligibility");
    uint32_t selected=UINT32_MAX;
    lie_expert_priority_candidate best={0};
    for(uint32_t i=0;i<count;++i) {
        if(!slots[i].eligible)continue;
        lie_expert_priority_candidate candidate={.used=slots[i].used,.slot=i};
        if(selected==UINT32_MAX || rules->compare(&candidate,&best,rules->context)<0) {
            best=candidate;selected=i;
        }
    }
    if(selected==UINT32_MAX)return fail(e,LIE_RESOURCE_LIMIT,"No evictable expert cache slot");
    *out=selected;return LIE_OK;
}
