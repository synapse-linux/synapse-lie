/* SPDX-License-Identifier: MIT */
/* Real private file I/O plus deliberately synthetic device/event transport.
 * No CPU forward, model payload or GPU inference/performance evidence. */
#include "lie/expert_cache.h"
#include <assert.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {void *pointer;uint32_t host;uint64_t bytes;} allocation;
typedef struct {uint32_t used,complete,consumer;void *to;const void *from;size_t bytes;} event;
typedef struct {
    allocation allocations[32];event events[64];
    uint32_t allocate_calls,releases,copies,records,fail_allocate,fail_copy,fail_record;
    uint32_t fail_poll,fail_drain,fail_event_release,fail_release,consumers;
    uint64_t completed_copy_bytes;
} transport;
typedef struct {char path[80];int fd;lie_weight_file *file;lie_expert_source sources[4];} fixture;
static unsigned char value(unsigned key,unsigned part,uint64_t at) {return (unsigned char)(key*47u+part*31u+at*17u+3u);}
static void fixture_open(fixture *f) {
    memset(f,0,sizeof(*f));strcpy(f->path,"/tmp/lie-expert-io-XXXXXX");
    f->fd=mkstemp(f->path);assert(f->fd>=0);
    unsigned char payload[196608];
    for(size_t i=0;i<sizeof(payload);++i)payload[i]=(unsigned char)(i*13u);
    uint64_t offset=3;
    for(unsigned k=0;k<4;++k) {
        f->sources[k].layer=k/2;f->sources[k].expert=k%2;f->sources[k].representation=1;
        for(unsigned j=0;j<3;++j) {
            uint64_t n=4097u+j*2237u+k*17u;
            assert(offset+n<sizeof(payload));
            for(uint64_t at=0;at<n;++at)payload[offset+at]=value(k,j,at);
            f->sources[k].part[j]=(lie_weight_source){.offset=offset,.bytes=n};
            offset+=n+7;
        }
    }
    assert(write(f->fd,payload,sizeof(payload))==(ssize_t)sizeof(payload));
    assert(lie_weight_file_reference_fd(f->fd,&f->file,NULL)==LIE_OK);
    for(unsigned k=0;k<4;++k)for(unsigned j=0;j<3;++j) {
        lie_weight_source *p=&f->sources[k].part[j];
        assert(lie_weight_source_range(f->file,p->offset,p->bytes,p,NULL)==LIE_OK);
    }
}
static void fixture_close(fixture *f) {
    lie_weight_close(&f->file);assert(!close(f->fd));assert(!unlink(f->path));
}
static lie_status allocate(void *context,uint64_t bytes,uint32_t host,void **out,lie_error *e) {
    (void)e;transport *t=context;++t->allocate_calls;
    void *p=calloc(1,(size_t)bytes);assert(p);
    for(unsigned i=0;i<32;++i)if(!t->allocations[i].pointer) {
        t->allocations[i]=(allocation){p,host,bytes};*out=p;
        return t->fail_allocate==t->allocate_calls?LIE_RESOURCE_LIMIT:LIE_OK;
    }
    abort();
}
static lie_status release(void *context,void *pointer,uint32_t host,lie_error *e) {
    (void)e;transport *t=context;
    if(t->fail_release) {--t->fail_release;return LIE_BACKEND_FAILED;}
    for(unsigned i=0;i<32;++i)if(t->allocations[i].pointer==pointer) {
        assert(t->allocations[i].host==host);free(pointer);t->allocations[i].pointer=NULL;++t->releases;return LIE_OK;
    }
    abort();
}
static event *new_event(transport *t,uint32_t consumer) {
    for(unsigned i=0;i<64;++i)if(!t->events[i].used) {
        t->events[i]=(event){.used=1,.consumer=consumer};return t->events+i;
    }
    abort();
}
static lie_status copy(void *context,void *to,const void *from,size_t bytes,void **out,lie_error *e) {
    (void)e;transport *t=context;event *v=new_event(t,0);
    v->to=to;v->from=from;v->bytes=bytes;*out=v;++t->copies;
    /* Defers memcpy until explicit synthetic completion. */
    if(t->fail_copy) {--t->fail_copy;return LIE_BACKEND_FAILED;}
    return LIE_OK;
}
static lie_status record(void *context,uintptr_t queue,void **out,lie_error *e) {
    (void)e;assert(queue==17);transport *t=context;*out=new_event(t,1);++t->records;
    if(t->fail_record) {--t->fail_record;return LIE_BACKEND_FAILED;}
    return LIE_OK;
}
static lie_status event_poll(void *context,void *handle,uint32_t *complete,lie_error *e) {
    (void)e;transport *t=context;event *v=handle;assert(v && v->used);
    if(t->fail_poll) {--t->fail_poll;return LIE_BACKEND_FAILED;}
    *complete=v->complete;return LIE_OK;
}
static lie_status event_release(void *context,void **handle,lie_error *e) {
    (void)e;transport *t=context;
    if(t->fail_event_release) {--t->fail_event_release;return LIE_BACKEND_FAILED;}
    event *v=*handle;assert(v && v->used && v->complete);*v=(event){0};*handle=NULL;return LIE_OK;
}
static void complete_events(transport *t,uint32_t consumers) {
    for(unsigned i=0;i<64;++i) {
        event *v=t->events+i;if(!v->used || v->complete || (v->consumer && !consumers))continue;
        if(!v->consumer) {memcpy(v->to,v->from,v->bytes);t->completed_copy_bytes+=v->bytes;}
        v->complete=1;
    }
}
static lie_status drain(void *context,lie_error *e) {
    (void)e;transport *t=context;
    if(t->fail_drain) {--t->fail_drain;return LIE_BACKEND_FAILED;}
    complete_events(t,1);return LIE_OK;
}
static lie_expert_cache_backend backend(transport *t) {
    return (lie_expert_cache_backend){.abi_version=LIE_EXPERT_CACHE_ABI,.struct_bytes=sizeof(lie_expert_cache_backend),
        .context=t,.allocate=allocate,.release=release,.copy=copy,.record_consumer=record,
        .poll=event_poll,.release_event=event_release,.drain=drain};
}
static lie_expert_cache_options options(uint32_t slots) {
    return (lie_expert_cache_options){.abi_version=LIE_EXPERT_CACHE_ABI,.struct_bytes=sizeof(lie_expert_cache_options),
        .slots=slots,.max_requests=4,.max_routes=8,.piece_bytes=4096,.part_count=3,
        .topology=LIE_EXPERT_TOPOLOGY_UNIFIED,.model_domain=123,
        .metadata_budget_bytes=4u<<20,.device_budget_bytes=4u<<20,.staging_budget_bytes=4u<<20};
}
static lie_expert_cache *create(fixture *f,transport *t,uint32_t slots) {
    lie_expert_cache *c=NULL;lie_expert_cache_options o=options(slots);lie_expert_cache_backend b=backend(t);lie_error e={0};
    lie_status rc=lie_expert_cache_create(&o,f->sources,4,&b,NULL,NULL,&c,&e);
    if(rc!=LIE_OK)fprintf(stderr,"cache create: %d %s (allocation calls %u)\n",rc,e.message,t->allocate_calls);
    assert(rc==LIE_OK && c);return c;
}
static void io_wait(lie_expert_cache *c) {
    struct pollfd fd={.fd=lie_expert_cache_fd(c),.events=POLLIN};assert(poll(&fd,1,2)>=0);
}
static lie_expert_view await(lie_expert_cache *c,transport *t,lie_expert_ticket ticket) {
    lie_error e={0};
    for(unsigned i=0;i<3000;++i) {
        complete_events(t,0);assert(lie_expert_cache_progress(c,&e)==LIE_OK);
        lie_expert_view view={0};uint32_t ready=0;
        assert(lie_expert_cache_borrow(c,ticket,&ready,&view,&e)==LIE_OK);
        if(ready)return view;
        io_wait(c);
    }
    assert(!"expert read completion deadline");return (lie_expert_view){0};
}
static void verify(fixture *f,lie_expert_view view,const uint32_t *keys,uint32_t count) {
    assert(view.count==count && view.model_domain==123);
    assert(view.part_count && view.part_count<=LIE_EXPERT_CACHE_PARTS);
    for(uint32_t i=0;i<count;++i)for(unsigned j=0;j<view.part_count;++j) {
        const unsigned char *p=(const unsigned char*)view.parts[j]+view.slots[i]*view.stride[j];
        /* Synthetic catalogues with >3 parts alias the original fixture ranges. */
        for(uint64_t at=0;at<f->sources[keys[i]].part[j].bytes;++at)assert(p[at]==value(keys[i],j%3u,at));
    }
}
static void retire(lie_expert_cache *c,transport *t,lie_expert_ticket ticket) {
    assert(lie_expert_cache_retire(c,ticket,17,NULL)==LIE_OK);
    complete_events(t,1);assert(lie_expert_cache_progress(c,NULL)==LIE_OK);
}
static void close_cache(lie_expert_cache **c,transport *t) {
    assert(lie_expert_cache_stop(*c,NULL)==LIE_OK);
    assert(lie_expert_cache_drain(*c,NULL)==LIE_OK);
    for(unsigned i=0;i<3000;++i) {
        (void)lie_expert_cache_progress(*c,NULL);
        lie_status rc=lie_expert_cache_close(c,NULL);
        if(rc==LIE_OK)break;
        assert(rc==LIE_RESOURCE_LIMIT && *c);io_wait(*c);
    }
    assert(!*c);
    for(unsigned i=0;i<32;++i)assert(!t->allocations[i].pointer);
    for(unsigned i=0;i<64;++i)assert(!t->events[i].used);
}
static void planning(fixture *f) {
    lie_expert_cache_options o=options(2);lie_expert_cache_sizes p={0},saved;
    assert(lie_expert_cache_plan(&o,f->sources,4,&p,NULL)==LIE_OK);
    assert(p.worker_stack_bytes==512u*1024u && p.staging_bytes==2u*(4096u+3u*4096u));
    saved=p;o.device_budget_bytes=p.device_bytes-1;
    assert(lie_expert_cache_plan(&o,f->sources,4,&p,NULL)==LIE_RESOURCE_LIMIT && !memcmp(&p,&saved,sizeof(p)));
    o=options(2);o.metadata_budget_bytes=0;
    assert(lie_expert_cache_plan(&o,f->sources,4,&p,NULL)==LIE_RESOURCE_LIMIT);
    o=options(2);o.piece_bytes=4097;
    assert(lie_expert_cache_plan(&o,f->sources,4,&p,NULL)==LIE_INVALID);
    o=options(2);lie_expert_source sources[4];memcpy(sources,f->sources,sizeof(sources));sources[1].expert=0;
    assert(lie_expert_cache_plan(&o,sources,4,&p,NULL)==LIE_INVALID);
}
static void lifetime(fixture *f) {
    transport t={0};lie_expert_cache *c=create(f,&t,2);lie_error e={0};
    uint32_t a[]={0,1,0},b[]={0},incoming[]={2,1};lie_expert_ticket first={0},peer={0},next={0};
    assert(lie_expert_cache_request(c,LIE_EXPERT_DEMAND,a,3,&first,&e)==LIE_OK);
    assert(lie_expert_cache_request(c,LIE_EXPERT_DEMAND,b,1,&peer,&e)==LIE_OK);
    lie_expert_view va=await(c,&t,first);verify(f,va,a,3);assert(va.slots[0]==va.slots[2]);
    lie_expert_view vb=await(c,&t,peer);verify(f,vb,b,1);
    assert(lie_expert_cache_cancel(c,first,&e)==LIE_INVALID);
    uint32_t missing=2;lie_expert_ticket unchanged={.generation=999};next=unchanged;
    assert(lie_expert_cache_request(c,LIE_EXPERT_DEMAND,&missing,1,&next,&e)==LIE_RESOURCE_LIMIT);
    assert(next.generation==999);
    assert(lie_expert_cache_retire(c,first,17,&e)==LIE_OK);
    assert(lie_expert_cache_progress(c,&e)==LIE_OK);
    assert(lie_expert_cache_request(c,LIE_EXPERT_DEMAND,&missing,1,&next,&e)==LIE_RESOURCE_LIMIT);
    assert(lie_expert_cache_retire(c,peer,17,&e)==LIE_OK);
    complete_events(&t,1);assert(lie_expert_cache_progress(c,&e)==LIE_OK);
    assert(lie_expert_cache_cancel(c,first,&e)==LIE_INVALID);
    /* Make key0 newer than key1, then put a miss BEFORE the older hit. The
     * DS4 all-hit protection must preserve key1 rather than evicting it. */
    assert(lie_expert_cache_request(c,LIE_EXPERT_DEMAND,b,1,&peer,&e)==LIE_OK);
    vb=await(c,&t,peer);verify(f,vb,b,1);retire(c,&t,peer);
    uint32_t invalid[]={2,99};
    assert(lie_expert_cache_request(c,LIE_EXPERT_DEMAND,invalid,2,&next,&e)==LIE_INVALID);
    assert(lie_expert_cache_request(c,LIE_EXPERT_DEMAND,incoming,2,&next,&e)==LIE_OK);
    va=await(c,&t,next);verify(f,va,incoming,2);retire(c,&t,next);
    lie_expert_cache_info info={0};assert(lie_expert_cache_snapshot(c,&info,&e)==LIE_OK);
    assert(info.completed_loads==3 && info.evictions==1 && info.joined_loads[0]==1);
    assert(info.hits[0]>=2 && info.transfer_bytes==t.completed_copy_bytes);
    assert(info.read_bytes>=info.transfer_bytes && info.requests_live==0);
    assert(!strcmp(info.priority_name,"ds4-selected-lru-v1") && !strcmp(info.ram_implementation,"NOT_IMPLEMENTED"));
    close_cache(&c,&t);
}
static void optional(fixture *f) {
    transport t={0};lie_expert_cache *c=create(f,&t,2);lie_expert_ticket seed={0},bg={0},demand={0};
    uint32_t zero=0,one=1,pair[]={1,2};
    assert(lie_expert_cache_request(c,LIE_EXPERT_SEED,&zero,1,&seed,NULL)==LIE_OK);
    for(unsigned i=0;i<3000;++i) {
        complete_events(&t,0);assert(lie_expert_cache_progress(c,NULL)==LIE_OK);
        lie_status rc=lie_expert_cache_pin(c,seed,NULL);
        if(rc==LIE_OK)break;
        assert(rc==LIE_RESOURCE_LIMIT);io_wait(c);
    }
    lie_expert_cache_info info={0};assert(lie_expert_cache_snapshot(c,&info,NULL)==LIE_OK && info.pinned_slots==1);
    assert(lie_expert_cache_request(c,LIE_EXPERT_DEMAND,pair,2,&demand,NULL)==LIE_RESOURCE_LIMIT);
    assert(lie_expert_cache_request(c,LIE_EXPERT_PREFETCH,&one,1,&bg,NULL)==LIE_OK);
    assert(lie_expert_cache_request(c,LIE_EXPERT_SEED,&one,1,&seed,NULL)==LIE_RESOURCE_LIMIT);
    assert(lie_expert_cache_request(c,LIE_EXPERT_DEMAND,&one,1,&demand,NULL)==LIE_OK);
    lie_expert_view v=await(c,&t,demand);verify(f,v,&one,1);retire(c,&t,demand);
    assert(lie_expert_cache_cancel(c,bg,NULL)==LIE_OK);
    assert(lie_expert_cache_snapshot(c,&info,NULL)==LIE_OK && info.prefetch_used==1);
    assert(lie_expert_cache_unpin(c,&zero,1,NULL)==LIE_OK);
    assert(lie_expert_cache_request(c,LIE_EXPERT_DEMAND,pair,2,&demand,NULL)==LIE_OK);
    v=await(c,&t,demand);verify(f,v,pair,2);retire(c,&t,demand);
    close_cache(&c,&t);
}
static void complete_next_table(fixture *f) {
    transport t={0};lie_expert_cache *c=NULL;lie_expert_source sources[4];
    memcpy(sources,f->sources,sizeof(sources));
    for(unsigned k=0;k<4;++k)for(unsigned j=0;j<3;++j)sources[k].part[j].bytes=sources[0].part[j].bytes;
    lie_expert_cache_options o=options(4);lie_expert_cache_backend b=backend(&t);
    assert(lie_expert_cache_create(&o,sources,4,&b,NULL,NULL,&c,NULL)==LIE_OK);
    uint32_t keys[]={0,1};lie_expert_ticket seed={0},prefetch={.generation=444},demand={0};
    lie_expert_optional_outcome result=LIE_EXPERT_OPTION_STARTED;
    assert(lie_expert_cache_seed(c,999,keys,2,2,0,&seed,&result,NULL)==LIE_INVALID);
    assert(lie_expert_cache_seed(c,123,keys,2,2,1,&seed,&result,NULL)==LIE_OK && result==LIE_EXPERT_SKIP_COLD && !t.copies);
    assert(lie_expert_cache_seed(c,123,keys,2,2,0,&seed,&result,NULL)==LIE_OK && result==LIE_EXPERT_OPTION_STARTED);
    (void)await(c,&t,seed);retire(c,&t,seed);
    assert(lie_expert_cache_prefetch_next(c,0,0,&prefetch,&result,NULL)==LIE_OK && result==LIE_EXPERT_SKIP_GEOMETRY && prefetch.generation==444);
    assert(lie_expert_cache_prefetch_next(c,0,1,&prefetch,&result,NULL)==LIE_OK && result==LIE_EXPERT_OPTION_STARTED);
    lie_expert_view view=await(c,&t,prefetch);assert(view.count==2);retire(c,&t,prefetch);
    uint32_t key=2;
    assert(lie_expert_cache_request(c,LIE_EXPERT_DEMAND,&key,1,&demand,NULL)==LIE_OK);
    view=await(c,&t,demand);retire(c,&t,demand);
    assert(lie_expert_cache_prefetch_next(c,0,1,&prefetch,&result,NULL)==LIE_OK && result==LIE_EXPERT_SKIP_EMPTY);
    lie_expert_cache_info info={0};assert(lie_expert_cache_snapshot(c,&info,NULL)==LIE_OK);
    assert(info.prefetch_used==1 && info.completed_loads==4 && info.evictions==0);
    assert(info.prefetch_outcomes[LIE_EXPERT_OPTION_STARTED]==1);
    close_cache(&c,&t);
}
static void cancelled_before_io(fixture *f) {
    transport t={0};lie_expert_cache *c=create(f,&t,2);lie_expert_ticket ticket={0};uint32_t key=0;
    assert(lie_expert_cache_request(c,LIE_EXPERT_DEMAND,&key,1,&ticket,NULL)==LIE_OK);
    assert(lie_expert_cache_cancel(c,ticket,NULL)==LIE_OK);
    assert(lie_expert_cache_progress(c,NULL)==LIE_OK);
    lie_expert_cache_info info={0};assert(lie_expert_cache_snapshot(c,&info,NULL)==LIE_OK);
    assert(!info.ready_slots && !info.loading_slots && !info.read_bytes && !t.copies);
    close_cache(&c,&t);
}
static void failed_copy(fixture *f) {
    transport t={.fail_copy=1};lie_expert_cache *c=create(f,&t,2);lie_expert_ticket ticket={0};uint32_t key=0;
    assert(lie_expert_cache_request(c,LIE_EXPERT_DEMAND,&key,1,&ticket,NULL)==LIE_OK);
    lie_status result=LIE_OK;
    for(unsigned i=0;i<3000 && result==LIE_OK;++i) {result=lie_expert_cache_progress(c,NULL);io_wait(c);}
    assert(result==LIE_BACKEND_FAILED && t.copies==1);
    uint32_t ready=55;lie_expert_view v={.count=77};
    assert(lie_expert_cache_borrow(c,ticket,&ready,&v,NULL)==LIE_BACKEND_FAILED && ready==55 && v.count==77);
    assert(lie_expert_cache_cancel(c,ticket,NULL)==LIE_OK);
    assert(lie_expert_cache_stop(c,NULL)==LIE_OK);
    assert(lie_expert_cache_close(&c,NULL)==LIE_RESOURCE_LIMIT && c);
    t.fail_drain=1;
    assert(lie_expert_cache_drain(c,NULL)==LIE_BACKEND_FAILED);
    assert(lie_expert_cache_close(&c,NULL)==LIE_RESOURCE_LIMIT && c);
    close_cache(&c,&t);
}
static void failed_consumer(fixture *f) {
    transport t={0};lie_expert_cache *c=create(f,&t,2);lie_expert_ticket ticket={0};uint32_t key=0;
    assert(lie_expert_cache_request(c,LIE_EXPERT_DEMAND,&key,1,&ticket,NULL)==LIE_OK);
    (void)await(c,&t,ticket);
    assert(lie_expert_cache_stop(c,NULL)==LIE_OK);
    assert(lie_expert_cache_drain(c,NULL)==LIE_INVALID); /* Cannot revoke a borrowed view. */
    t.fail_record=1;
    assert(lie_expert_cache_retire(c,ticket,17,NULL)==LIE_BACKEND_FAILED);
    close_cache(&c,&t);
}
static void failed_event(fixture *f,uint32_t on_release) {
    transport t={0};lie_expert_cache *c=create(f,&t,2);uint32_t key=0;lie_expert_ticket ticket={0};
    assert(lie_expert_cache_request(c,LIE_EXPERT_DEMAND,&key,1,&ticket,NULL)==LIE_OK);
    (void)await(c,&t,ticket);
    assert(lie_expert_cache_retire(c,ticket,17,NULL)==LIE_OK);
    complete_events(&t,1);
    if(on_release)t.fail_event_release=1;else t.fail_poll=1;
    assert(lie_expert_cache_progress(c,NULL)==LIE_BACKEND_FAILED);
    assert(lie_expert_cache_close(&c,NULL)==LIE_RESOURCE_LIMIT && c);
    close_cache(&c,&t);
}
static void cancel_during_upload(fixture *f) {
    transport t={0};lie_expert_cache *c=create(f,&t,2);uint32_t key=0;lie_expert_ticket ticket={0};
    assert(lie_expert_cache_request(c,LIE_EXPERT_DEMAND,&key,1,&ticket,NULL)==LIE_OK);
    for(unsigned i=0;i<3000 && !t.copies;++i) {assert(lie_expert_cache_progress(c,NULL)==LIE_OK);io_wait(c);}
    assert(t.copies);
    assert(lie_expert_cache_cancel(c,ticket,NULL)==LIE_OK);
    lie_expert_cache_info info={0};assert(lie_expert_cache_snapshot(c,&info,NULL)==LIE_OK && info.copies_live);
    /* No staging/slot reuse until the delayed synthetic copy reads its source. */
    assert(lie_expert_cache_progress(c,NULL)==LIE_OK);
    complete_events(&t,0);assert(lie_expert_cache_progress(c,NULL)==LIE_OK);
    close_cache(&c,&t);
}
static void failed_allocation(fixture *f) {
    transport t={.fail_allocate=3};lie_expert_cache *c=NULL;
    lie_expert_cache_options o=options(2);lie_expert_cache_backend b=backend(&t);
    assert(lie_expert_cache_create(&o,f->sources,4,&b,NULL,NULL,&c,NULL)==LIE_BACKEND_FAILED && c);
    t.fail_release=1;
    assert(lie_expert_cache_close(&c,NULL)==LIE_BACKEND_FAILED && c);
    close_cache(&c,&t);assert(t.allocate_calls==3 && t.releases==3);
}
static void source_changed(void) {
    fixture f;fixture_open(&f);transport t={0};lie_expert_cache *c=create(&f,&t,2);
    uint32_t key=0;lie_expert_ticket ticket={0};
    assert(lie_expert_cache_request(c,LIE_EXPERT_DEMAND,&key,1,&ticket,NULL)==LIE_OK);
    assert(!ftruncate(f.fd,0));
    lie_status rc=LIE_OK;
    for(unsigned i=0;i<3000 && rc==LIE_OK;++i) {rc=lie_expert_cache_progress(c,NULL);io_wait(c);}
    assert(rc==LIE_BACKEND_FAILED && !t.copies);
    close_cache(&c,&t);fixture_close(&f);
}
static void repeated_windows(fixture *f) {
    transport t={0};lie_expert_cache *c=create(f,&t,2);lie_expert_ticket old={0};
    for(unsigned i=0;i<64;++i) {
        uint32_t a=i%4,b=(i+1)%4,keys[]={a,b,a,b,a};lie_expert_ticket ticket={0};
        assert(lie_expert_cache_request(c,LIE_EXPERT_DEMAND,keys,5,&ticket,NULL)==LIE_OK);
        if(old.generation)assert(lie_expert_cache_cancel(c,old,NULL)==LIE_INVALID);
        lie_expert_view view=await(c,&t,ticket);verify(f,view,keys,5);retire(c,&t,ticket);old=ticket;
    }
    close_cache(&c,&t);
    c=create(f,&t,2);
    assert(lie_expert_cache_cancel(c,old,NULL)==LIE_INVALID);
    close_cache(&c,&t);
}
static void generic_bundles(fixture *f) {
    const uint32_t counts[]={1,2,5,LIE_EXPERT_CACHE_PARTS};
    for(unsigned n=0;n<sizeof(counts)/sizeof(counts[0]);++n) {
        fixture generic=*f;transport t={0};lie_expert_cache *c=NULL;
        lie_expert_cache_options o=options(2);o.part_count=counts[n];
        for(unsigned k=0;k<4;++k)for(unsigned j=0;j<LIE_EXPERT_CACHE_PARTS;++j)
            generic.sources[k].part[j]=j<o.part_count?f->sources[k].part[j%3u]:(lie_weight_source){0};
        lie_expert_cache_backend b=backend(&t);lie_expert_cache_sizes sizes={0};
        assert(lie_expert_cache_plan(&o,generic.sources,4,&sizes,NULL)==LIE_OK);
        assert(lie_expert_cache_create(&o,generic.sources,4,&b,NULL,NULL,&c,NULL)==LIE_OK);
        uint32_t keys[]={0,3};lie_expert_ticket ticket={0};
        assert(lie_expert_cache_request(c,LIE_EXPERT_DEMAND,keys,2,&ticket,NULL)==LIE_OK);
        lie_expert_view v=await(c,&t,ticket);assert(v.part_count==counts[n]);
        verify(&generic,v,keys,2);retire(c,&t,ticket);close_cache(&c,&t);
        generic.sources[0].part[o.part_count==LIE_EXPERT_CACHE_PARTS?0:o.part_count]=f->sources[0].part[0];
        if(o.part_count<LIE_EXPERT_CACHE_PARTS)
            assert(lie_expert_cache_plan(&o,generic.sources,4,&sizes,NULL)==LIE_INVALID);
        o.part_count=0;assert(lie_expert_cache_plan(&o,generic.sources,4,&sizes,NULL)==LIE_INVALID);
        o.part_count=LIE_EXPERT_CACHE_PARTS+1;assert(lie_expert_cache_plan(&o,generic.sources,4,&sizes,NULL)==LIE_INVALID);
    }
}
static void *foreign(void *context) {
    assert(lie_expert_cache_progress(context,NULL)==LIE_WRONG_OWNER);return NULL;
}
int main(void) {
    fixture f;fixture_open(&f);planning(&f);lifetime(&f);optional(&f);
    complete_next_table(&f);cancelled_before_io(&f);cancel_during_upload(&f);
    failed_copy(&f);failed_consumer(&f);failed_event(&f,0);failed_event(&f,1);failed_allocation(&f);
    transport t={0};lie_expert_cache *c=create(&f,&t,2);pthread_t thread;
    assert(!pthread_create(&thread,NULL,foreign,c));assert(!pthread_join(thread,NULL));close_cache(&c,&t);
    repeated_windows(&f);generic_bundles(&f);fixture_close(&f);source_changed();
    puts("PASS: bounded expert cache, real file I/O, synthetic copy/consumer lifetime (NOT-INFERENCE)");
    return 0;
}
