/* SPDX-License-Identifier: MIT */
/* Complete-next-table capacity/protection gates adapted from
 * ds4_cuda.cu::ds4_gpu_stream_expert_cache_prefetch at the recorded pin.
 * Retain third_party/ds4-expert-priority-NOTICE and ds4-spark-top5/LICENSE. */
#include "expert_cache_internal.h"

static lie_status outcome(lie_expert_cache *c,lie_expert_optional_outcome value,
    lie_expert_optional_outcome *out) {
    *out=value;c->info.prefetch_outcomes[value]=ec_add(c->info.prefetch_outcomes[value],1);
    return LIE_OK;
}
lie_status lie_expert_cache_prefetch_next(lie_expert_cache *c,uint32_t current,uint32_t next,
    lie_expert_ticket *ticket,lie_expert_optional_outcome *result,lie_error *e) {
    lie_status rc=ec_owner(c,e);if(rc!=LIE_OK)return rc;
    if(!ticket || !result)return ec_fail(e,LIE_INVALID,"Missing expert prefetch result destination");
    if(c->info.failed)return ec_poison(c,e,"Expert cache is poisoned");
    if(c->info.stopping)return ec_fail(e,LIE_CANCELLED,"Expert cache is stopping");
    uint32_t first_current=UINT32_MAX,first_next=UINT32_MAX,ncurrent=0,nnext=0;
    for(uint32_t i=0;i<c->source_count;++i) {
        if(c->sources[i].layer==current) {if(first_current==UINT32_MAX)first_current=i;++ncurrent;}
        if(c->sources[i].layer==next) {if(first_next==UINT32_MAX)first_next=i;++nnext;}
    }
    if(current==next || !ncurrent || !nnext)
        return outcome(c,LIE_EXPERT_SKIP_GEOMETRY,result);
    if((uint64_t)ncurrent+nnext>c->options.slots || nnext>c->options.max_routes)
        return outcome(c,LIE_EXPERT_SKIP_CAPACITY,result);
    const lie_expert_source *shape=c->sources+first_current;
    for(uint32_t i=0;i<c->source_count;++i)if(c->sources[i].layer==current || c->sources[i].layer==next) {
        const lie_expert_source *s=c->sources+i;
        if(s->representation!=shape->representation)return outcome(c,LIE_EXPERT_SKIP_GEOMETRY,result);
        for(unsigned j=0;j<c->options.part_count;++j)if(s->part[j].bytes!=shape->part[j].bytes)
            return outcome(c,LIE_EXPERT_SKIP_GEOMETRY,result);
    }
    uint32_t missing=0;
    for(uint32_t i=0;i<nnext;++i) {
        c->background_keys[i]=first_next+i;
        if(c->key_slot[first_next+i]==UINT32_MAX)++missing;
    }
    if(!missing)return outcome(c,LIE_EXPERT_SKIP_EMPTY,result);
    for(uint32_t i=0;i<c->options.max_requests;++i)if(c->requests[i].state!=ER_FREE &&
        c->requests[i].kind!=LIE_EXPERT_DEMAND)return outcome(c,LIE_EXPERT_SKIP_BUSY,result);
    c->guard_layer=current;c->guard_valid=1;
    rc=lie_expert_cache_request(c,LIE_EXPERT_PREFETCH,c->background_keys,nnext,ticket,e);
    c->guard_valid=0;
    if(rc==LIE_RESOURCE_LIMIT)return outcome(c,LIE_EXPERT_SKIP_CAPACITY,result);
    if(rc!=LIE_OK)return rc;
    return outcome(c,LIE_EXPERT_OPTION_STARTED,result);
}
lie_status lie_expert_cache_seed(lie_expert_cache *c,uint64_t domain,const uint32_t *keys,
    uint32_t count,uint32_t limit,uint32_t cold,lie_expert_ticket *ticket,
    lie_expert_optional_outcome *result,lie_error *e) {
    lie_status rc=ec_owner(c,e);if(rc!=LIE_OK)return rc;
    if(!ticket || !result || cold>1 || domain!=c->options.model_domain ||
       (count && !keys) || count>LIE_EXPERT_CACHE_MAX_SOURCES)
        return ec_fail(e,LIE_INVALID,"Invalid or foreign expert hotlist seed");
    if(c->info.failed)return ec_poison(c,e,"Expert cache is poisoned");
    if(c->info.stopping)return ec_fail(e,LIE_CANCELLED,"Expert cache is stopping");
    if(cold) {*result=LIE_EXPERT_SKIP_COLD;return LIE_OK;}
    if(!count || !limit) {*result=LIE_EXPERT_SKIP_EMPTY;return LIE_OK;}
    if(count>limit)count=limit;
    if(count>c->options.slots)count=c->options.slots;
    if(count>c->options.max_routes)count=c->options.max_routes;
    rc=lie_expert_cache_request(c,LIE_EXPERT_SEED,keys,count,ticket,e);
    if(rc==LIE_RESOURCE_LIMIT) {*result=LIE_EXPERT_SKIP_CAPACITY;return LIE_OK;}
    if(rc!=LIE_OK)return rc;
    *result=LIE_EXPERT_OPTION_STARTED;return LIE_OK;
}
