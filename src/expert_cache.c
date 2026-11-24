/* SPDX-License-Identifier: MIT */
#include "expert_cache_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>

/* Process-lifetime tickets do not repeat when malloc reuses an owner address. */
static _Atomic uint64_t ticket_clock=0;
static uint64_t next_ticket(void) {
    uint64_t old=atomic_load_explicit(&ticket_clock,memory_order_relaxed);
    while(old!=UINT64_MAX) {
        if(atomic_compare_exchange_weak_explicit(&ticket_clock,&old,old+1,
            memory_order_relaxed,memory_order_relaxed))return old+1;
    }
    return 0;
}
lie_status ec_fail(lie_error *e,lie_status code,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return code;
}
lie_status ec_owner(lie_expert_cache *c,lie_error *e) {
    if(!c)return ec_fail(e,LIE_INVALID,"Missing expert cache owner");
    return pthread_equal(c->owner,pthread_self())?LIE_OK:
        ec_fail(e,LIE_WRONG_OWNER,"Expert cache belongs to another creator");
}
lie_status ec_poison(lie_expert_cache *c,lie_error *e,const char *message) {
    if(!c->info.failed) {
        c->info.failed=1;
        snprintf(c->error.message,sizeof(c->error.message),"%s",message);
    }
    if(e)*e=c->error;
    return LIE_BACKEND_FAILED;
}
uint64_t ec_add(uint64_t a,uint64_t b) {return UINT64_MAX-a<b?UINT64_MAX:a+b;}
static int account(uint64_t *total,uint64_t count,uint64_t bytes) {
    if(count && bytes>(UINT64_MAX-*total)/count)return 0;
    *total+=count*bytes;return *total<=SIZE_MAX;
}
static lie_io_options io_options(void) {
    return (lie_io_options){.slots=EC_STAGE_COUNT,.argument_bytes=sizeof(ec_read),
        .memory_budget_bytes=SIZE_MAX,.workers=1};
}
lie_status lie_expert_cache_plan(const lie_expert_cache_options *o,const lie_expert_source *sources,
    uint32_t count,lie_expert_cache_sizes *out,lie_error *e) {
    if(!o || !sources || !out || o->abi_version!=LIE_EXPERT_CACHE_ABI ||
       o->struct_bytes!=sizeof(*o) || !o->slots || o->slots>LIE_EXPERT_PRIORITY_MAX_SLOTS ||
       !count || count>LIE_EXPERT_CACHE_MAX_SOURCES || o->slots>count ||
       !o->max_requests || o->max_requests>LIE_EXPERT_CACHE_MAX_REQUESTS ||
       !o->max_routes || o->max_routes>LIE_EXPERT_CACHE_MAX_SOURCES ||
       !o->part_count || o->part_count>LIE_EXPERT_CACHE_PARTS ||
       o->piece_bytes<EC_ALIGN || o->piece_bytes>64u*1024u*1024u || o->piece_bytes%EC_ALIGN ||
       !o->model_domain ||
       (o->topology!=LIE_EXPERT_TOPOLOGY_UNIFIED && o->topology!=LIE_EXPERT_TOPOLOGY_DISCRETE))
        return ec_fail(e,LIE_INVALID,"Invalid expert cache geometry or topology");
    lie_expert_cache_sizes p={.metadata_bytes=sizeof(lie_expert_cache),
        .worker_stack_bytes=LIE_IO_WORKER_STACK_BYTES};
    for(uint32_t i=0;i<count;++i) {
        const lie_expert_source *s=sources+i;
        if(!s->representation || (i && (s->layer<sources[i-1].layer ||
            (s->layer==sources[i-1].layer && s->expert<=sources[i-1].expert))))
            return ec_fail(e,LIE_INVALID,"Expert catalogue must have unique ordered layer/expert keys and representations");
        for(unsigned j=0;j<LIE_EXPERT_CACHE_PARTS;++j) {
            if(j>=o->part_count) {
                if(s->part[j].file || s->part[j].offset || s->part[j].bytes)
                    return ec_fail(e,LIE_INVALID,"Unused expert bundle descriptors must be zero");
                continue;
            }
            uint64_t n=s->part[j].bytes;
            if(!s->part[j].file || !n || n>SIZE_MAX-15u ||
               s->part[j].offset>INT64_MAX || n>(uint64_t)INT64_MAX-s->part[j].offset)
                return ec_fail(e,LIE_INVALID,"Invalid original expert source extent");
            n=(n+15u)&~UINT64_C(15);
            if(n>p.stride[j])p.stride[j]=n;
        }
    }
    size_t io_bytes=0;lie_io_options io=io_options();
    if(lie_io_storage(&io,&io_bytes)!=LIE_IO_OK ||
       !account(&p.metadata_bytes,count,sizeof(lie_expert_source)+2u*sizeof(uint32_t)) ||
       !account(&p.metadata_bytes,o->slots,sizeof(ec_slot)+sizeof(lie_expert_priority_slot)) ||
       !account(&p.metadata_bytes,o->max_requests,sizeof(ec_request)) ||
       !account(&p.metadata_bytes,(uint64_t)o->max_requests*o->max_routes,sizeof(uint32_t)) ||
       !account(&p.metadata_bytes,o->max_routes,2u*sizeof(uint32_t)) ||
       !account(&p.metadata_bytes,1,io_bytes))
        return ec_fail(e,LIE_RESOURCE_LIMIT,"Expert cache metadata plan overflows");
    for(unsigned j=0;j<o->part_count;++j)if(!account(&p.device_bytes,o->slots,p.stride[j]))
        return ec_fail(e,LIE_RESOURCE_LIMIT,"Expert device arena plan overflows");
    p.staging_bytes=EC_STAGE_COUNT*((uint64_t)o->piece_bytes+3u*EC_ALIGN);
    if(p.metadata_bytes>o->metadata_budget_bytes || p.device_bytes>o->device_budget_bytes ||
       p.staging_bytes>o->staging_budget_bytes)
        return ec_fail(e,LIE_RESOURCE_LIMIT,"Expert cache exceeds its complete metadata, device or staging budget");
    *out=p;return LIE_OK;
}
lie_status lie_expert_cache_create(const lie_expert_cache_options *o,const lie_expert_source *sources,
    uint32_t count,const lie_expert_cache_backend *backend,const lie_expert_priority_rules *rules,
    lie_wake *notice,lie_expert_cache **out,lie_error *e) {
    if(!out || *out || !backend || backend->abi_version!=LIE_EXPERT_CACHE_ABI ||
       backend->struct_bytes!=sizeof(*backend) || !backend->allocate || !backend->release ||
       !backend->copy || !backend->record_consumer || !backend->poll ||
       !backend->release_event || !backend->drain)
        return ec_fail(e,LIE_INVALID,"Invalid expert cache backend or destination");
    if(!rules)rules=lie_expert_priority_default();
    if(rules->abi_version!=LIE_EXPERT_PRIORITY_ABI || rules->struct_bytes!=sizeof(*rules) ||
       !rules->name || !rules->name[0] || !rules->version || !rules->compare)
        return ec_fail(e,LIE_INVALID,"Invalid expert cache priority rules");
    lie_expert_cache_sizes sizes;
    lie_status rc=lie_expert_cache_plan(o,sources,count,&sizes,e);if(rc!=LIE_OK)return rc;
    for(uint32_t i=0;i<count;++i)for(unsigned j=0;j<o->part_count;++j) {
        rc=lie_weight_source_check(&sources[i].part[j],e);if(rc!=LIE_OK)return rc;
    }
    lie_expert_cache *c=calloc(1,sizeof(*c));
    if(!c)return ec_fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate expert cache owner");
    c->owner=pthread_self();c->options=*o;c->sizes=sizes;c->backend=*backend;
    c->rules=*rules;c->source_count=count;c->direct=1;*out=c;
    c->sources=calloc(count,sizeof(*c->sources));
    c->key_slot=malloc((size_t)count*sizeof(*c->key_slot));
    c->proposed_key_slot=malloc((size_t)count*sizeof(*c->proposed_key_slot));
    c->slots=calloc(o->slots,sizeof(*c->slots));
    c->priority=calloc(o->slots,sizeof(*c->priority));
    c->requests=calloc(o->max_requests,sizeof(*c->requests));
    c->maps=calloc((size_t)o->max_requests*o->max_routes,sizeof(*c->maps));
    c->proposal=calloc(o->max_routes,sizeof(*c->proposal));
    c->background_keys=calloc(o->max_routes,sizeof(*c->background_keys));
    if(!c->sources || !c->key_slot || !c->proposed_key_slot || !c->slots ||
       !c->priority || !c->requests || !c->maps || !c->proposal || !c->background_keys) {
        c->info.stopping=1;return ec_poison(c,e,"Cannot allocate expert cache bounded metadata");
    }
    memcpy(c->sources,sources,(size_t)count*sizeof(*sources));
    for(uint32_t i=0;i<count;++i)c->key_slot[i]=UINT32_MAX;
    for(uint32_t i=0;i<o->max_requests;++i)c->requests[i].map=c->maps+(size_t)i*o->max_routes;
    for(unsigned j=0;j<o->part_count;++j) {
        rc=backend->allocate(backend->context,sizes.stride[j]*o->slots,0,&c->parts[j],e);
        if(rc!=LIE_OK || !c->parts[j])goto failed;
        if(sizes.stride[j]*o->slots>UINTPTR_MAX-(uintptr_t)c->parts[j])goto failed;
    }
    for(unsigned j=0;j<EC_STAGE_COUNT;++j) {
        ec_buffer *b=c->buffers+j;
        rc=backend->allocate(backend->context,sizes.staging_bytes/EC_STAGE_COUNT,1,&b->raw,e);
        if(rc!=LIE_OK || !b->raw || sizes.staging_bytes/EC_STAGE_COUNT>UINTPTR_MAX-(uintptr_t)b->raw)goto failed;
        uintptr_t aligned=((uintptr_t)b->raw+EC_ALIGN-1u)&~(uintptr_t)(EC_ALIGN-1u);
        b->aligned=(unsigned char *)aligned;
    }
    lie_io_options io=io_options();
    lie_io_status created=notice?lie_io_create_notified(&io,notice,&c->io):lie_io_create(&io,&c->io);
    if(created!=LIE_IO_OK)goto failed;
    return LIE_OK;
failed:
    c->info.stopping=1;
    if(c->io)(void)lie_io_stop(c->io);
    return ec_poison(c,e,"Expert cache allocation or I/O worker creation failed; retain owner for checked close");
}
static ec_request *ticket(lie_expert_cache *c,lie_expert_ticket t) {
    if(t.owner!=c || !t.generation || t.index>=c->options.max_requests || !c->requests)return NULL;
    ec_request *r=c->requests+t.index;
    return r->state!=ER_FREE && r->generation==t.generation?r:NULL;
}
static uint32_t held(const ec_slot *s) {return s->holds[0]+s->holds[1]+s->holds[2];}
void ec_empty(lie_expert_cache *c,uint32_t index) {
    ec_slot *s=c->slots+index;
    if(s->state!=EC_EMPTY) {
        c->key_slot[s->key]=UINT32_MAX;
        if(s->prefetched)c->info.prefetch_unused=ec_add(c->info.prefetch_unused,1);
    }
    *s=(ec_slot){0};
}
void ec_drop_request(lie_expert_cache *c,ec_request *r) {
    for(uint32_t i=0;i<r->count;++i)--c->slots[r->map[i]].holds[r->kind];
    r->state=ER_FREE;r->count=0;
}
static int ready(const lie_expert_cache *c,const ec_request *r) {
    for(uint32_t i=0;i<r->count;++i)if(c->slots[r->map[i]].state!=EC_READY)return 0;
    return 1;
}
lie_status lie_expert_cache_request(lie_expert_cache *c,lie_expert_request_kind kind,
    const uint32_t *keys,uint32_t count,lie_expert_ticket *out,lie_error *e) {
    lie_status rc=ec_owner(c,e);if(rc!=LIE_OK)return rc;
    if(c->info.failed)return ec_poison(c,e,"Expert cache is poisoned");
    if(c->info.stopping)return ec_fail(e,LIE_CANCELLED,"Expert cache is stopping");
    if(!keys || !out || !count || count>c->options.max_routes || kind>LIE_EXPERT_PREFETCH || kind<LIE_EXPERT_DEMAND)
        return ec_fail(e,LIE_INVALID,"Invalid expert cache demand");
    uint32_t request=UINT32_MAX;
    for(uint32_t i=0;i<c->options.max_requests;++i) {
        if(c->requests[i].state==ER_FREE && request==UINT32_MAX)request=i;
        if(kind!=LIE_EXPERT_DEMAND && c->requests[i].state!=ER_FREE && c->requests[i].kind!=LIE_EXPERT_DEMAND)
            return ec_fail(e,LIE_RESOURCE_LIMIT,"Optional expert preparation skipped: background request already active");
    }
    if(request==UINT32_MAX || c->generation==UINT64_MAX || c->clock==UINT64_MAX ||
       count>UINT64_MAX-c->sequence)
        return ec_fail(e,LIE_RESOURCE_LIMIT,"Expert request capacity or generation exhausted");
    for(uint32_t i=0;i<count;++i) {
        if(keys[i]>=c->source_count)return ec_fail(e,LIE_INVALID,"Expert cache key is outside the immutable catalogue");
        for(unsigned j=0;j<c->options.part_count;++j) {
            rc=lie_weight_source_check(&c->sources[keys[i]].part[j],e);
            if(rc!=LIE_OK)return ec_poison(c,e,"Expert source identity changed before demand admission");
        }
    }
    memcpy(c->proposed_key_slot,c->key_slot,(size_t)c->source_count*sizeof(uint32_t));
    for(uint32_t i=0;i<c->options.slots;++i) {
        const ec_slot *s=c->slots+i;
        uint32_t guarded=c->guard_valid && s->state!=EC_EMPTY &&
            c->sources[s->key].layer==c->guard_layer;
        c->priority[i]=(lie_expert_priority_slot){.used=s->used,
            .eligible=!guarded && !held(s) && !s->pinned && s->state!=EC_LOADING && !s->inflight};
    }
    /* Protect every hit in the complete request BEFORE selecting any miss. */
    for(uint32_t i=0;i<count;++i) {
        uint32_t at=c->key_slot[keys[i]];
        if(at!=UINT32_MAX)c->priority[at].eligible=0;
    }
    for(uint32_t i=0;i<count;++i) {
        uint32_t key=keys[i],at=c->proposed_key_slot[key];
        if(at==UINT32_MAX) {
            rc=lie_expert_priority_victim(&c->rules,c->priority,c->options.slots,&at,e);
            if(rc!=LIE_OK)return rc;
            c->priority[at].eligible=0;c->proposed_key_slot[key]=at;
        }
        c->proposal[i]=at;
    }
    uint64_t generation=next_ticket();
    if(!generation)return ec_fail(e,LIE_RESOURCE_LIMIT,"Expert process ticket generation exhausted");
    uint64_t stamp=++c->clock;
    ec_request *r=c->requests+request;
    r->generation=generation;c->generation=generation;r->state=ER_WAIT;r->kind=(uint32_t)kind;r->count=count;
    for(uint32_t i=0;i<count;++i) {
        uint32_t at=c->proposal[i],key=keys[i];ec_slot *s=c->slots+at;
        if(s->state==EC_EMPTY || s->key!=key) {
            if(s->state==EC_READY)c->info.evictions=ec_add(c->info.evictions,1);
            ec_empty(c,at);
            *s=(ec_slot){.state=EC_LOADING,.key=key,.used=stamp,.sequence=++c->sequence,
                .prefetched=kind==LIE_EXPERT_PREFETCH};
            c->key_slot[key]=at;
            c->info.misses[kind]=ec_add(c->info.misses[kind],1);
        } else if(s->used!=stamp) {
            if(s->state==EC_READY)c->info.hits[kind]=ec_add(c->info.hits[kind],1);
            else c->info.joined_loads[kind]=ec_add(c->info.joined_loads[kind],1);
        }
        s->used=stamp;++s->holds[kind];r->map[i]=at;
    }
    c->info.requests[kind]=ec_add(c->info.requests[kind],1);
    uint64_t live=0;
    for(uint32_t i=0;i<c->options.slots;++i)if(c->slots[i].state!=EC_EMPTY)
        for(unsigned j=0;j<c->options.part_count;++j)live+=c->sources[c->slots[i].key].part[j].bytes;
    if(live>c->info.peak_slot_bytes)c->info.peak_slot_bytes=live;
    *out=(lie_expert_ticket){c,r->generation,request};return LIE_OK;
}
lie_status lie_expert_cache_borrow(lie_expert_cache *c,lie_expert_ticket t,
    uint32_t *is_ready,lie_expert_view *out,lie_error *e) {
    lie_status rc=ec_owner(c,e);if(rc!=LIE_OK)return rc;
    ec_request *r=ticket(c,t);
    if(!r || !is_ready || !out || r->state!=ER_WAIT)return ec_fail(e,LIE_INVALID,"Invalid expert cache borrow ticket");
    if(c->info.failed)return ec_poison(c,e,"Expert cache is poisoned");
    if(!ready(c,r)) {*is_ready=0;return LIE_OK;}
    for(uint32_t i=0;i<r->count;++i)for(unsigned j=0;j<c->options.part_count;++j) {
        rc=lie_weight_source_check(&c->sources[c->slots[r->map[i]].key].part[j],e);
        if(rc!=LIE_OK)return ec_poison(c,e,"Expert source identity changed before consumer admission");
    }
    if(r->kind==LIE_EXPERT_DEMAND)for(uint32_t i=0;i<r->count;++i) {
        ec_slot *s=c->slots+r->map[i];
        if(s->prefetched) {c->info.prefetch_used=ec_add(c->info.prefetch_used,1);s->prefetched=0;}
    }
    *is_ready=1;
    lie_expert_view v={.slots=r->map,.count=r->count,.part_count=c->options.part_count,
        .model_domain=c->options.model_domain};
    for(unsigned j=0;j<c->options.part_count;++j) {v.parts[j]=c->parts[j];v.stride[j]=c->sizes.stride[j];}
    r->state=ER_BORROWED;*out=v;return LIE_OK;
}
lie_status lie_expert_cache_retire(lie_expert_cache *c,lie_expert_ticket t,uintptr_t queue,lie_error *e) {
    lie_status rc=ec_owner(c,e);if(rc!=LIE_OK)return rc;
    ec_request *r=ticket(c,t);
    if(!r || r->state!=ER_BORROWED || !queue)return ec_fail(e,LIE_INVALID,"Invalid expert consumer retirement");
    r->state=ER_UNCERTAIN;c->drained=0;
    rc=c->backend.record_consumer(c->backend.context,queue,&r->event,e);
    if(rc!=LIE_OK || !r->event)return ec_poison(c,e,"Expert consumer fence failed; explicit drain required");
    r->state=ER_RETIRING;return LIE_OK;
}
lie_status lie_expert_cache_cancel(lie_expert_cache *c,lie_expert_ticket t,lie_error *e) {
    lie_status rc=ec_owner(c,e);if(rc!=LIE_OK)return rc;
    ec_request *r=ticket(c,t);
    if(!r || r->state!=ER_WAIT)return ec_fail(e,LIE_INVALID,"Cannot cancel a stale, borrowed or retiring expert ticket");
    c->info.cancelled_requests=ec_add(c->info.cancelled_requests,1);
    ec_drop_request(c,r);return LIE_OK;
}
lie_status lie_expert_cache_ticket_snapshot(lie_expert_cache *c,lie_expert_ticket t,
    lie_expert_ticket_info *out,lie_error *e) {
    lie_status rc=ec_owner(c,e);if(rc!=LIE_OK)return rc;
    if(!out || t.owner!=c || !t.generation || t.index>=c->options.max_requests)
        return ec_fail(e,LIE_INVALID,"Invalid expert ticket observation");
    ec_request *r=ticket(c,t);lie_expert_ticket_info info={0};
    if(r) {
        info.live=1;info.ready=r->state==ER_WAIT && ready(c,r);
        info.borrowed=r->state==ER_BORROWED;
        info.retiring=r->state==ER_RETIRING || r->state==ER_UNCERTAIN;
    }
    *out=info;return LIE_OK;
}
lie_status lie_expert_cache_pin(lie_expert_cache *c,lie_expert_ticket t,lie_error *e) {
    lie_status rc=ec_owner(c,e);if(rc!=LIE_OK)return rc;
    ec_request *r=ticket(c,t);
    if(c->info.failed)return ec_poison(c,e,"Expert cache is poisoned");
    if(!r || r->state!=ER_WAIT || r->kind!=LIE_EXPERT_SEED)return ec_fail(e,LIE_INVALID,"Resident pin requires an unborrowed seed ticket");
    if(!ready(c,r))return ec_fail(e,LIE_RESOURCE_LIMIT,"Resident expert seed is not complete");
    for(uint32_t i=0;i<r->count;++i)c->slots[r->map[i]].pinned=1;
    ec_drop_request(c,r);return LIE_OK;
}
lie_status lie_expert_cache_unpin(lie_expert_cache *c,const uint32_t *keys,uint32_t count,lie_error *e) {
    lie_status rc=ec_owner(c,e);if(rc!=LIE_OK)return rc;
    if(!keys || !count || count>c->options.max_routes)return ec_fail(e,LIE_INVALID,"Invalid resident expert keys");
    for(uint32_t i=0;i<count;++i)if(keys[i]>=c->source_count || c->key_slot[keys[i]]==UINT32_MAX ||
        !c->slots[c->key_slot[keys[i]]].pinned)return ec_fail(e,LIE_INVALID,"Resident expert pin is absent");
    for(uint32_t i=0;i<count;++i)c->slots[c->key_slot[keys[i]]].pinned=0;
    return LIE_OK;
}
lie_status lie_expert_cache_snapshot(lie_expert_cache *c,lie_expert_cache_info *out,lie_error *e) {
    lie_status rc=ec_owner(c,e);if(rc!=LIE_OK)return rc;
    if(!out)return ec_fail(e,LIE_INVALID,"Missing expert cache snapshot destination");
    lie_expert_cache_info v=c->info;
    v.metadata_bytes=c->sizes.metadata_bytes;v.staging_bytes=c->sizes.staging_bytes;
    v.worker_stack_bytes=c->sizes.worker_stack_bytes;
    v.priority_name=c->rules.name;v.priority_version=c->rules.version;
    v.ram_implementation=lie_expert_stream_ram_implementation();
    if(c->slots)for(uint32_t i=0;i<c->options.slots;++i) {
        ec_slot *s=c->slots+i;
        if(s->state==EC_EMPTY)continue;
        if(s->state==EC_READY)++v.ready_slots;else ++v.loading_slots;
        v.pinned_slots+=s->pinned;
        for(unsigned j=0;j<c->options.part_count;++j)v.slot_bytes+=c->sources[s->key].part[j].bytes;
    }
    if(v.slot_bytes>c->info.peak_slot_bytes)c->info.peak_slot_bytes=v.slot_bytes;
    v.peak_slot_bytes=c->info.peak_slot_bytes;
    if(c->requests)for(uint32_t i=0;i<c->options.max_requests;++i)v.requests_live+=c->requests[i].state!=ER_FREE;
    for(unsigned i=0;i<EC_STAGE_COUNT;++i) {
        v.reads_live+=c->buffers[i].state==EB_READ;
        v.copies_live+=c->buffers[i].state==EB_COPY || c->buffers[i].state==EB_UNCERTAIN;
    }
    lie_io_state io={0};
    if(!c->io || (lie_io_snapshot(c->io,&io)==LIE_IO_OK && io.worker_done))v.io_done=1;
    *out=v;return LIE_OK;
}
int lie_expert_cache_fd(const lie_expert_cache *c) {return c?lie_io_fd(c->io):-1;}
