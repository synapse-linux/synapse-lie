/* SPDX-License-Identifier: MIT */
/* File/region/event lifetime fixture ONLY. Synthetic bytes, no neural math,
 * original model, accelerator, vendor header/runtime or inference worker. */
#define lie_backend_open_batch resident_fixture_open_batch
#define lie_model_close resident_fixture_model_close
#include "fake_executor.c"
#undef lie_backend_open_batch
#undef lie_model_close
#include "lie/region_execution.h"
#include "execution_fixture.h"
#include <errno.h>
#include <fcntl.h>
#include <sys/eventfd.h>
#include <unistd.h>

#define FIXTURE_CALLS 8u
#define FIXTURE_EVENTS 32u
#define FIXTURE_MODELS 8u
typedef struct {
    uint64_t id;lie_region_call call;
    unsigned tag,region,offset,submitted,start,count,inflight,cancelled,short_routes;
    uint32_t keys[5];
} fixture_call;
typedef struct fixture_runtime fixture_runtime;
typedef struct {fixture_runtime *runtime;unsigned used,consumer,call;uint64_t generation;} fixture_event;
struct fixture_runtime {
    lie_model *model;lie_weight_file *file;int ready_fd;
    unsigned parts,per_layer,source_count,drained,admitted;
    lie_expert_source sources[8];uint32_t seeds[8],layers[2];
    fixture_call calls[FIXTURE_CALLS];fixture_event events[FIXTURE_EVENTS];
};
static pthread_mutex_t registry_gate=PTHREAD_MUTEX_INITIALIZER;
static fixture_runtime *registry[FIXTURE_MODELS];
static atomic_uint fixture_parts=5,fixture_fault,staged_opens,models_closed,models_live;
static atomic_uint allocations,releases,event_count,call_count,begin_count[2],window_count[2];
static atomic_uint weight_checks,cancel_count,drain_count,release_count,admit_count,waiting[16],progress_count,reads_waiting;
static atomic_bool holds[16],decode_held[16],copies_held;
static atomic_uint_fast64_t fixture_identity;
#if defined(TEST_EXECUTION_READ_GATE)
static pthread_mutex_t read_gate=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t read_changed=PTHREAD_COND_INITIALIZER;
static bool reads_held;
ssize_t __real_pread(int,void *,size_t,off_t);
ssize_t __wrap_pread(int fd,void *data,size_t bytes,off_t offset) {
    pthread_mutex_lock(&read_gate);
    if(reads_held) {
        atomic_fetch_add(&reads_waiting,1);
        while(reads_held)pthread_cond_wait(&read_changed,&read_gate);
        atomic_fetch_sub(&reads_waiting,1);
    }
    pthread_mutex_unlock(&read_gate);return __real_pread(fd,data,bytes,offset);
}
void execution_fixture_hold_reads(bool value) {
    pthread_mutex_lock(&read_gate);reads_held=value;pthread_cond_broadcast(&read_changed);pthread_mutex_unlock(&read_gate);
}
#endif
static void notify(fixture_runtime *r) {
    uint64_t one=1;ssize_t n;do {n=write(r->ready_fd,&one,sizeof(one));}while(n<0 && errno==EINTR);
    assert(n==(ssize_t)sizeof(one) || (n<0 && errno==EAGAIN));
}
void execution_fixture_reset(unsigned parts,unsigned fault) {
    assert(!atomic_load(&models_live) && !atomic_load(&event_count) && !atomic_load(&call_count));
    assert(parts && parts<=LIE_EXPERT_CACHE_PARTS);atomic_store(&fixture_parts,parts);atomic_store(&fixture_fault,fault);
    atomic_store(&staged_opens,0);atomic_store(&models_closed,0);atomic_store(&allocations,0);atomic_store(&releases,0);
    atomic_store(&weight_checks,0);atomic_store(&cancel_count,0);atomic_store(&drain_count,0);
    atomic_store(&release_count,0);atomic_store(&admit_count,0);atomic_store(&copies_held,false);
    atomic_store(&progress_count,0);assert(!atomic_load(&reads_waiting));
    for(unsigned i=0;i<2;++i) {atomic_store(begin_count+i,0);atomic_store(window_count+i,0);}
    for(unsigned i=0;i<16;++i) {atomic_store(holds+i,false);atomic_store(decode_held+i,false);atomic_store(waiting+i,0);}
    fake_calls_reset();fake_decode_delay_ns(0);
}
execution_fixture_counts execution_fixture_snapshot(void) {
    execution_fixture_counts out={.staged_opens=atomic_load(&staged_opens),.models_closed=atomic_load(&models_closed),
        .models_live=atomic_load(&models_live),.allocations=atomic_load(&allocations),.releases=atomic_load(&releases),
        .events_live=atomic_load(&event_count),.calls_live=atomic_load(&call_count),.weight_checks=atomic_load(&weight_checks),
        .cancel=atomic_load(&cancel_count),.drain=atomic_load(&drain_count),.release=atomic_load(&release_count),.admit=atomic_load(&admit_count),
        .progress=atomic_load(&progress_count),.reads_waiting=atomic_load(&reads_waiting)};
    for(unsigned i=0;i<2;++i) {out.begin[i]=atomic_load(begin_count+i);out.windows[i]=atomic_load(window_count+i);}
    for(unsigned i=0;i<16;++i)out.waiting[i]=atomic_load(waiting+i);
    return out;
}
static void notify_models(void) {
    pthread_mutex_lock(&registry_gate);
    for(unsigned i=0;i<FIXTURE_MODELS;++i)if(registry[i])notify(registry[i]);
    pthread_mutex_unlock(&registry_gate);
}
void execution_fixture_hold(unsigned tag,bool value) {assert(tag<16);atomic_store(holds+tag,value);notify_models();}
void execution_fixture_hold_copies(bool value) {atomic_store(&copies_held,value);notify_models();}
void execution_fixture_hold_decode(unsigned tag,bool value) {assert(tag<16);atomic_store(decode_held+tag,value);notify_models();}
static fixture_runtime *runtime(lie_model *m) {
    owner(m);fixture_runtime *r=NULL;pthread_mutex_lock(&registry_gate);
    for(unsigned i=0;i<FIXTURE_MODELS;++i)if(registry[i] && registry[i]->model==m)r=registry[i];
    pthread_mutex_unlock(&registry_gate);return r;
}
static fixture_call *call_at(fixture_runtime *r,uint64_t id) {
    for(unsigned i=0;i<FIXTURE_CALLS;++i)if(r->calls[i].id==id)return r->calls+i;
    assert(!"stale numerical operation");return NULL;
}
static unsigned char pattern(unsigned key,unsigned part) {return (unsigned char)(1u+key*19u+part*7u);}
int lie_backend_region_execution_supported(void) {return 1;}
lie_status lie_backend_open_batch(const char *path,const lie_model_options *options,uint32_t width,lie_model **out,lie_error *e) {
    if(options->struct_bytes==sizeof(*options))return resident_fixture_open_batch(path,options,width,out,e);
    if(options->struct_bytes!=sizeof(lie_model_load_options))return error(e,LIE_UNSUPPORTED,"Unknown load envelope");
    const lie_model_load_options *load=(const lie_model_load_options *)(const void *)options;
    if(load->abi_version!=LIE_MODEL_LOAD_ABI || load->struct_bytes!=sizeof(*load) || load->core_managed_weights!=1)
        return error(e,LIE_UNSUPPORTED,"Invalid core-managed load envelope");
    lie_model_options base=*options;base.struct_bytes=sizeof(base);
    lie_status rc=resident_fixture_open_batch(path,&base,width,out,e);if(rc!=LIE_OK)return rc;
    fixture_runtime *r=calloc(1,sizeof(*r));assert(r);r->model=*out;r->parts=atomic_load(&fixture_parts);
    r->per_layer=r->parts==16?2:r->parts==1?3:4;r->source_count=2*r->per_layer;r->drained=1;
    r->ready_fd=eventfd(0,EFD_NONBLOCK|EFD_CLOEXEC);assert(r->ready_fd>=0);
    char name[]="/tmp/lie-core-execution-XXXXXX";int fd=mkstemp(name);assert(fd>=0);assert(unlink(name)==0);
    unsigned char block[4096];
    for(unsigned key=0;key<r->source_count;++key)for(unsigned part=0;part<r->parts;++part) {
        memset(block,pattern(key,part),sizeof(block));assert(write(fd,block,sizeof(block))==(ssize_t)sizeof(block));
    }
    assert(lie_weight_file_reference_fd(fd,&r->file,e)==LIE_OK);assert(close(fd)==0);
    for(unsigned key=0;key<r->source_count;++key) {
        lie_expert_source *s=r->sources+key;s->layer=key/r->per_layer;s->expert=key%r->per_layer;s->representation=17+r->parts;
        for(unsigned part=0;part<r->parts;++part)assert(lie_weight_source_range(r->file,
            ((uint64_t)key*r->parts+part)*4096u,64u+part*16u,s->part+part,e)==LIE_OK);
    }
    for(unsigned i=0;i<r->per_layer;++i) {r->seeds[2*i]=i;r->seeds[2*i+1]=r->per_layer+i;}
    r->layers[0]=0;r->layers[1]=1;
    pthread_mutex_lock(&registry_gate);unsigned found=0;
    for(unsigned i=0;i<FIXTURE_MODELS;++i)if(!registry[i]) {registry[i]=r;found=1;break;}
    pthread_mutex_unlock(&registry_gate);assert(found);
    atomic_fetch_add(&staged_opens,1);atomic_fetch_add(&models_live,1);return LIE_OK;
}
lie_status lie_model_close(lie_model **model,lie_error *e) {
    fixture_runtime *r=runtime(*model);
    if(r) {
        for(unsigned i=0;i<FIXTURE_CALLS;++i)assert(!r->calls[i].id);
        for(unsigned i=0;i<FIXTURE_EVENTS;++i)assert(!r->events[i].used);
        pthread_mutex_lock(&registry_gate);
        for(unsigned i=0;i<FIXTURE_MODELS;++i)if(registry[i]==r)registry[i]=NULL;
        pthread_mutex_unlock(&registry_gate);
        assert(close(r->ready_fd)==0);lie_weight_close(&r->file);free(r);
        atomic_fetch_add(&models_closed,1);atomic_fetch_sub(&models_live,1);
    }
    return resident_fixture_model_close(model,e);
}
static fixture_event *event_new(fixture_runtime *r) {
    for(unsigned i=0;i<FIXTURE_EVENTS;++i)if(!r->events[i].used) {
        r->events[i]=(fixture_event){.runtime=r,.used=1};atomic_fetch_add(&event_count,1);return r->events+i;
    }
    assert(!"unbounded fixture events");return NULL;
}
static lie_status memory_allocate(void *ctx,uint64_t bytes,uint32_t host,void **out,lie_error *e) {
    (void)host;(void)e;fixture_runtime *r=ctx;owner(r->model);assert(bytes && bytes<=SIZE_MAX);
    assert(posix_memalign(out,4096,(size_t)bytes)==0);memset(*out,0,(size_t)bytes);
    atomic_fetch_add(&allocations,1);return LIE_OK;
}
static lie_status memory_release(void *ctx,void *pointer,uint32_t host,lie_error *e) {
    (void)host;(void)e;fixture_runtime *r=ctx;owner(r->model);free(pointer);atomic_fetch_add(&releases,1);return LIE_OK;
}
static lie_status memory_copy(void *ctx,void *device,const void *host,size_t bytes,void **event,lie_error *e) {
    (void)e;fixture_runtime *r=ctx;owner(r->model);assert(r->admitted);memcpy(device,host,bytes);
    *event=event_new(r);r->drained=0;notify(r);return LIE_OK;
}
static lie_status memory_record(void *ctx,uintptr_t queue,void **event,lie_error *e) {
    (void)e;fixture_runtime *r=ctx;owner(r->model);assert(queue && queue<=FIXTURE_CALLS);
    fixture_call *c=r->calls+queue-1;assert(c->id && c->inflight);
    fixture_event *v=event_new(r);v->consumer=1;v->call=(unsigned)queue-1;v->generation=c->id;
    *event=v;notify(r);return LIE_OK;
}
static unsigned window_ready(fixture_runtime *r,fixture_call *c) {
    bool held=atomic_load(holds+c->tag) ||
        (c->call.phase==LIE_REGION_DECODE && atomic_load(decode_held+c->tag));
    return r->drained || !(c->region&1u) || !held;
}
static lie_status memory_poll(void *ctx,void *event,uint32_t *done,lie_error *e) {
    (void)e;fixture_runtime *r=ctx;owner(r->model);fixture_event *v=event;assert(v->used && v->runtime==r);
    if(v->consumer) {fixture_call *c=r->calls+v->call;assert(c->id==v->generation);*done=window_ready(r,c);}
    else *done=r->drained || !atomic_load(&copies_held);
    return LIE_OK;
}
static lie_status memory_event_release(void *ctx,void **event,lie_error *e) {
    fixture_runtime *r=ctx;owner(r->model);uint32_t done=0;assert(memory_poll(ctx,*event,&done,e)==LIE_OK && done);
    ((fixture_event *)*event)->used=0;*event=NULL;atomic_fetch_sub(&event_count,1);return LIE_OK;
}
static lie_status memory_drain(void *ctx,lie_error *e) {(void)e;fixture_runtime *r=ctx;owner(r->model);r->drained=1;notify(r);return LIE_OK;}
static lie_status numerical_admit(lie_model *m,lie_error *e) {
    (void)e;fixture_runtime *r=runtime(m);assert(r && !r->admitted);r->admitted=1;atomic_fetch_add(&admit_count,1);return LIE_OK;
}
static lie_status numerical_begin(lie_model *m,const lie_region_call *call,uint64_t *id,lie_error *e) {
    (void)e;fixture_runtime *r=runtime(m);assert(r && r->admitted);
    for(unsigned i=0;i<FIXTURE_CALLS;++i)if(!r->calls[i].id) {
        fixture_call *c=r->calls+i;*c=(fixture_call){.id=atomic_fetch_add(&fixture_identity,1)+1,.call=*call};
        int32_t tag=call->phase==LIE_REGION_PREFILL?(call->prefix_count>1?call->prefix[1]:0):call->sequences[0]->prompt[1];
        c->tag=tag>=0 && tag<16?(unsigned)tag:0;c->short_routes=call->rows==1 && c->tag==2;
        *id=c->id;atomic_fetch_add(begin_count+call->phase,1);atomic_fetch_add(&call_count,1);return LIE_OK;
    }
    return LIE_RESOURCE_LIMIT;
}
static lie_status numerical_next(lie_model *m,uint64_t id,lie_region_region *out,lie_error *e) {
    (void)e;fixture_runtime *r=runtime(m);fixture_call *c=call_at(r,id);assert(!c->inflight);
    if(c->region==4) {*out=(lie_region_region){.complete=1};return LIE_OK;}
    unsigned base=c->region>=2?r->per_layer:0;
    c->keys[0]=base;c->keys[1]=base+r->per_layer-1;c->keys[2]=base;c->keys[3]=base+r->per_layer/2;c->keys[4]=base+1;
    unsigned keyed=c->region&1u,count=keyed?(c->short_routes?1:5):0;
    if(atomic_load(&fixture_fault)==EXEC_FIXTURE_BAD_KEY && keyed)c->keys[0]=r->source_count;
    *out=(lie_region_region){.serial=c->region+1,.count=count,.keys=count?c->keys:NULL,
        .consumer_queue=(uintptr_t)(c-r->calls)+1,.prefetch_next=keyed && base==0,.current_stage=0,.next_stage=1};
    if(atomic_load(&fixture_fault)==EXEC_FIXTURE_REPLAY && c->region==2)out->serial=2;
    return LIE_OK;
}
static lie_status numerical_submit(lie_model *m,uint64_t id,uint64_t serial,uint32_t start,
    uint32_t count,const lie_expert_view *view,lie_error *e) {
    fixture_runtime *r=runtime(m);fixture_call *c=call_at(r,id);
    assert(!c->inflight && serial==c->region+1 && start==c->offset);
    assert((count!=0)==(view!=NULL));
    if(view) {
        if(atomic_load(&fixture_fault)==EXEC_FIXTURE_SMALL_WINDOW)assert(count<=2);
        assert(view->count==count && view->part_count==r->parts && view->model_domain==m->domain);
        for(unsigned row=0;row<count;++row)for(unsigned part=0;part<r->parts;++part) {
            unsigned key=c->keys[start+row];assert(key<r->source_count);
            const unsigned char *bytes=(const unsigned char *)view->parts[part]+view->slots[row]*view->stride[part];
            for(unsigned k=0;k<64u+part*16u;++k)assert(bytes[k]==pattern(key,part));
            atomic_fetch_add(&weight_checks,1);
        }
    }
    c->inflight=1;c->submitted=1;c->start=start;c->count=count;r->drained=0;
    atomic_fetch_add(window_count+c->call.phase,1);
    if(!window_ready(r,c))atomic_store(waiting+c->tag,1);
    notify(r);
    if(view && atomic_load(&fixture_fault)==EXEC_FIXTURE_SUBMIT_FAILURE)
        return error(e,LIE_BACKEND_FAILED,"synthetic_partial_region_enqueue");
    return LIE_OK;
}
static lie_status numerical_poll(lie_model *m,uint64_t id,uint64_t serial,uint32_t start,uint32_t *done,lie_error *e) {
    fixture_runtime *r=runtime(m);fixture_call *c=call_at(r,id);
    assert(c->inflight && serial==c->region+1 && start==c->start);
    if(c->count && atomic_load(&fixture_fault)==EXEC_FIXTURE_POLL_FAILURE)
        return error(e,LIE_BACKEND_FAILED,"synthetic_numerical_event_failure");
    *done=window_ready(r,c);return LIE_OK;
}
static lie_status numerical_advance(lie_model *m,uint64_t id,uint64_t serial,uint32_t start,uint32_t count,lie_error *e) {
    (void)e;fixture_runtime *r=runtime(m);fixture_call *c=call_at(r,id);
    assert(c->inflight && window_ready(r,c) && serial==c->region+1 && start==c->offset && count==c->count);
    for(unsigned i=0;i<FIXTURE_EVENTS;++i)assert(!r->events[i].used || !r->events[i].consumer || r->events[i].generation!=c->id);
    c->inflight=0;
    if(c->cancelled)return LIE_CANCELLED;
    c->offset+=count;
    unsigned total=c->region&1u?(c->short_routes?1:5):0;
    if(c->offset==total) {++c->region;c->offset=0;}
    return LIE_OK;
}
static lie_status numerical_finish(lie_model *m,uint64_t id,lie_region_result *out,lie_error *e) {
    fixture_runtime *r=runtime(m);fixture_call *c=call_at(r,id);assert(!c->inflight && c->region==4);
    *out=(lie_region_result){.status=LIE_OK,.rows=c->call.rows};
    /* Existing deterministic transport fixture, NOT a CPU model forward. No
     * rendering/framing/padding of the original literal input is added. */
    if(c->call.phase==LIE_REGION_PREFILL) {
        out->status=lie_sequence_prefill(c->call.sequences[0],c->call.prefix,c->call.prefix_count,e);
        out->position=c->call.sequences[0]->position;
        if(atomic_load(&fixture_fault)==EXEC_FIXTURE_BAD_FRONTIER)--out->position;
    } else {
        lie_status rc=LIE_OK;
        if(c->call.rows==1) {
            out->decode[0].status=lie_sequence_decode(c->call.sequences[0],&out->decode[0].result,e);
            if(out->decode[0].status!=LIE_CANCELLED)rc=out->decode[0].status;
        } else rc=lie_sequences_decode(c->call.sequences,c->call.rows,out->decode,e);
        if(rc!=LIE_OK)return rc;
    }
    return LIE_OK;
}
static lie_status numerical_cancel(lie_model *m,uint64_t id,lie_error *e) {
    (void)e;fixture_runtime *r=runtime(m);fixture_call *c=call_at(r,id);assert(!c->cancelled);c->cancelled=1;
    atomic_fetch_add(&cancel_count,1);return LIE_OK;
}
static lie_status numerical_release(lie_model *m,uint64_t id,lie_error *e) {
    (void)e;fixture_runtime *r=runtime(m);fixture_call *c=call_at(r,id);assert(!c->inflight || r->drained || window_ready(r,c));
    for(unsigned i=0;i<FIXTURE_EVENTS;++i)assert(!r->events[i].used || !r->events[i].consumer || r->events[i].generation!=c->id);
    *c=(fixture_call){0};atomic_fetch_sub(&call_count,1);atomic_fetch_add(&release_count,1);return LIE_OK;
}
static lie_status numerical_progress(lie_model *m,lie_error *e) {
    atomic_fetch_add(&progress_count,1);
    fixture_runtime *r=runtime(m);uint64_t v;ssize_t n;do {n=read(r->ready_fd,&v,sizeof(v));}while(n<0 && errno==EINTR);
    if(n<0 && errno==EAGAIN)return LIE_OK;
    return n==(ssize_t)sizeof(v)?LIE_OK:error(e,LIE_BACKEND_FAILED,"synthetic_readiness_failure");
}
static lie_status numerical_drain(lie_model *m,lie_error *e) {
    (void)e;fixture_runtime *r=runtime(m);r->drained=1;atomic_fetch_add(&drain_count,1);notify(r);return LIE_OK;
}
lie_status lie_model_region_execution(lie_model *m,lie_region_api *api,lie_region_resources *resources,lie_error *e) {
    (void)e;fixture_runtime *r=runtime(m);if(!r)return LIE_UNSUPPORTED;
    *api=(lie_region_api){.abi_version=LIE_REGION_EXECUTION_ABI,.struct_bytes=sizeof(*api),.ready_fd=r->ready_fd,
        .admit=numerical_admit,.begin=numerical_begin,.next=numerical_next,.submit=numerical_submit,.poll=numerical_poll,
        .advance=numerical_advance,.finish=numerical_finish,.cancel=numerical_cancel,.release=numerical_release,
        .progress=numerical_progress,.drain=numerical_drain};
    *resources=(lie_region_resources){.abi_version=LIE_REGION_EXECUTION_ABI,.struct_bytes=sizeof(*resources),
        .catalogue=r->sources,.source_count=r->source_count,.part_count=r->parts,.max_keys=12,.max_calls=FIXTURE_CALLS,
        .minimum_live_bundles=1,.topology=LIE_EXPERT_TOPOLOGY_UNIFIED,.model_domain=m->domain,
        .recommended_bytes=UINT64_C(16)<<30,.available_bytes=UINT64_C(16)<<30,.reserved_bytes=1u<<20,
        .host_metadata_budget=8u<<20,.host_staging_budget=32u<<20,
        .memory={LIE_EXPERT_CACHE_ABI,sizeof(lie_expert_cache_backend),r,memory_allocate,memory_release,
            memory_copy,memory_record,memory_poll,memory_event_release,memory_drain},
        .seed_keys=r->seeds,.seed_count=r->source_count,.automatic_seed_limit=2,
        .resident_layers=r->layers,.resident_layer_count=2,.automatic_resident_layers=0};
    if(atomic_load(&fixture_fault)==EXEC_FIXTURE_BAD_BUDGET)resources->reserved_bytes=UINT64_MAX;
    if(atomic_load(&fixture_fault)==EXEC_FIXTURE_SMALL_WINDOW)resources->max_window_keys=2;
    if(atomic_load(&fixture_fault)==EXEC_FIXTURE_BAD_READY_FD) {
        int bad=dup(r->ready_fd);assert(bad>=0);assert(close(bad)==0);api->ready_fd=bad;
    }
    return LIE_OK;
}
