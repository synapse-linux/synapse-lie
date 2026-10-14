/* SPDX-License-Identifier: MIT */
/* Resource metadata/callback fixture only. No device or numerical forward. */
#include "lie/qwen_request_policy.h"
#include <assert.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned allocation,fail_allocation;
void *__real_calloc(size_t,size_t);
void *__wrap_calloc(size_t n,size_t size) {
    if(fail_allocation && ++allocation==fail_allocation)return NULL;
    return __real_calloc(n,size);
}
typedef struct { uint32_t kind,slot;uint64_t value; } event;
typedef struct {
    lie_qwen_request_policy *policy;lie_qwen_request_policy_view view[5];uint32_t version[5];
    uint64_t available;uint32_t resize_fault,reset_fault,empty_fault,live_fault;
    uint32_t reenter,loan,event_count;event events[1024];
} context;
static void log_event(context *c,uint32_t kind,uint32_t at,uint64_t value) {
    assert(c->event_count<1024);c->events[c->event_count++]=(event){kind,at,value};
}
static uint64_t total(uint32_t at,uint32_t rows) { return (uint64_t)rows*(12u+4u*at)+64u; }
static void reenter(context *c) {
    if(!c->reenter)return;
    lie_qwen_request_policy_status status;lie_qwen_request_slot_status slot={0};
    assert(lie_qwen_request_policy_snapshot(c->policy,&status,NULL)==LIE_OK);
    assert(lie_qwen_request_policy_slot(c->policy,0,&slot,NULL)==LIE_OK);
    uint32_t out=399,n=399;const uint32_t *ended=(const uint32_t *)c;
    lie_qwen_request_policy *loan=c->policy;
    assert(lie_qwen_request_policy_set_slot(c->policy,0,&slot,NULL)==LIE_INVALID);
    assert(lie_qwen_request_policy_set_kept(c->policy,NULL,0,NULL)==LIE_INVALID);
    assert(lie_qwen_request_policy_acquire(c->policy,&out,NULL)==LIE_INVALID && out==399);
    assert(lie_qwen_request_policy_grow(c->policy,0,1,0,UINT32_MAX,&out,NULL)==LIE_INVALID && out==399);
    assert(lie_qwen_request_policy_shrink(c->policy,0,0,NULL)==LIE_INVALID);
    assert(lie_qwen_request_policy_finish(c->policy,0,NULL)==LIE_INVALID);
    assert(lie_qwen_request_policy_make_room(c->policy,&ended,&n,NULL)==LIE_INVALID && n==399 && ended==(const uint32_t *)c);
    assert(lie_qwen_request_policy_close(&loan,NULL)==LIE_INVALID && loan==c->policy);
}
static lie_status fault(lie_error *e) { if(e)snprintf(e->message,sizeof(e->message),"Fixture callback failure");return LIE_BACKEND_FAILED; }
static lie_status live(void *ctx,uint64_t *out,lie_error *e) {
    context *c=ctx;reenter(c);log_event(c,1,0,c->available);
    if(c->live_fault)return fault(e);
    *out=c->available;return LIE_OK;
}
static lie_status observe(void *ctx,uint32_t at,lie_qwen_request_policy_view *out,lie_error *e) {
    (void)e;context *c=ctx;reenter(c);assert(at<5);*out=c->view[at];return LIE_OK;
}
static lie_status bytes(void *ctx,uint32_t at,uint32_t rows,uint64_t *out,uint64_t *layer,lie_error *e) {
    (void)e;context *c=ctx;reenter(c);*out=total(at,rows);*layer=(uint64_t)rows*(3u+at)+16u;return LIE_OK;
}
static lie_status resize(void *ctx,uint32_t at,uint32_t rows,lie_error *e) {
    context *c=ctx;reenter(c);log_event(c,3,at,rows);
    if(c->loan)return LIE_INVALID;
    if(c->resize_fault==1)return fault(e);
    c->view[at].capacity=rows;c->view[at].accounted_bytes=total(at,rows);++c->version[at];
    return c->resize_fault==2?fault(e):LIE_OK;
}
static lie_status reset(void *ctx,uint32_t at,lie_error *e) {
    context *c=ctx;reenter(c);log_event(c,2,at,0);
    if(c->loan)return LIE_INVALID;
    if(c->reset_fault)return fault(e);
    c->view[at].position=0;c->view[at].mtp_length=0;return LIE_OK;
}
static void drop(void *ctx,uint32_t at) { context *c=ctx;reenter(c);log_event(c,4,at,0); }
static void ended(void *ctx,uint32_t at,uint64_t sid) { context *c=ctx;reenter(c);log_event(c,5,at,sid); }
static lie_status empty(void *ctx,lie_error *e) { context *c=ctx;reenter(c);log_event(c,6,0,0);return c->empty_fault?fault(e):LIE_OK; }
static lie_qwen_request_policy_options options(uint64_t room,uint64_t reserve) {
    return (lie_qwen_request_policy_options){1,sizeof(lie_qwen_request_policy_options),5,8,256,8192,6,room,reserve,UINT64_MAX};
}
static lie_qwen_request_policy_ops operations(uint32_t cuda,uint32_t querying) {
    return (lie_qwen_request_policy_ops){1,sizeof(lie_qwen_request_policy_ops),querying?live:NULL,observe,bytes,resize,reset,drop,ended,cuda?empty:NULL};
}
static void create(context *c,uint64_t room,uint64_t reserve,uint32_t limit,uint32_t cuda,uint32_t querying) {
    memset(c,0,sizeof(*c));c->available=UINT64_MAX;
    for(uint32_t i=0;i<5;++i) { uint32_t first=limit<256?limit:256;c->view[i]=(lie_qwen_request_policy_view){first,limit,0,0,total(i,first)}; }
    lie_qwen_request_policy_options o=options(room,reserve);lie_qwen_request_policy_ops ops=operations(cuda,querying);
    uint64_t planned=0;assert(lie_qwen_request_policy_plan(&o,&planned,NULL)==LIE_OK);o.memory_budget_bytes=planned;
    assert(lie_qwen_request_policy_create(&o,&ops,c,&c->policy,NULL)==LIE_OK);
    assert(!c->event_count);lie_qwen_request_policy_status status;assert(lie_qwen_request_policy_snapshot(c->policy,&status,NULL)==LIE_OK);
    assert(status.metadata_bytes==planned && !status.gate.held_bytes && !status.gate.waits && !status.gate.ends && status.free_slots==5);
    o.slots=0;ops.observe=NULL; /* Copied descriptors. */
}
static void close_context(context *c) {
    unsigned events=c->event_count;assert(lie_qwen_request_policy_close(&c->policy,NULL)==LIE_OK && !c->policy && c->event_count==events);
    assert(lie_qwen_request_policy_close(&c->policy,NULL)==LIE_OK);
}
static void *foreign(void *ctx) {
    context *c=ctx;lie_qwen_request_policy *loan=c->policy;lie_qwen_request_policy_status status={.free_slots=399};
    lie_qwen_request_slot_status slot={.phase=LIE_QWEN_REQUEST_SLOT_RETIRED};uint32_t out=399,count=399;const uint32_t *done=(const uint32_t *)c;
    assert(lie_qwen_request_policy_snapshot(c->policy,&status,NULL)==LIE_WRONG_OWNER && status.free_slots==399);
    assert(lie_qwen_request_policy_slot(c->policy,0,&slot,NULL)==LIE_WRONG_OWNER && slot.phase==LIE_QWEN_REQUEST_SLOT_RETIRED);
    assert(lie_qwen_request_policy_set_slot(c->policy,0,&slot,NULL)==LIE_WRONG_OWNER);
    assert(lie_qwen_request_policy_set_kept(c->policy,NULL,0,NULL)==LIE_WRONG_OWNER);
    assert(lie_qwen_request_policy_acquire(c->policy,&out,NULL)==LIE_WRONG_OWNER && out==399);
    assert(lie_qwen_request_policy_grow(c->policy,0,1,0,UINT32_MAX,&out,NULL)==LIE_WRONG_OWNER && out==399);
    assert(lie_qwen_request_policy_shrink(c->policy,0,0,NULL)==LIE_WRONG_OWNER);
    assert(lie_qwen_request_policy_finish(c->policy,0,NULL)==LIE_WRONG_OWNER);
    assert(lie_qwen_request_policy_make_room(c->policy,&done,&count,NULL)==LIE_WRONG_OWNER && done==(const uint32_t *)c && count==399);
    assert(lie_qwen_request_policy_close(&loan,NULL)==LIE_WRONG_OWNER && loan==c->policy);return NULL;
}
static void controls(void) {
    context c={0};lie_qwen_request_policy_options o=options(1000000,128);lie_qwen_request_policy_ops ops=operations(1,1);uint64_t size=399;
    assert(lie_memory_gate_metadata_bytes()>0);
    o.abi_version=2;assert(lie_qwen_request_policy_plan(&o,&size,NULL)==LIE_INVALID && size==399);
    o.abi_version=1;o.struct_bytes=0;assert(lie_qwen_request_policy_create(&o,&ops,&c,&c.policy,NULL)==LIE_INVALID && !c.policy);
    o.struct_bytes=sizeof(o);o.slots=0;assert(lie_qwen_request_policy_plan(&o,&size,NULL)==LIE_INVALID && size==399);
    o.slots=5;assert(lie_qwen_request_policy_plan(&o,&size,NULL)==LIE_OK);o.memory_budget_bytes=size-1;size=399;
    assert(lie_qwen_request_policy_plan(&o,&size,NULL)==LIE_RESOURCE_LIMIT && size==399);
    o.memory_budget_bytes=UINT64_MAX;ops.reset=NULL;assert(lie_qwen_request_policy_create(&o,&ops,&c,&c.policy,NULL)==LIE_INVALID && !c.policy);
    ops=operations(1,1);
    for(unsigned i=1;i<=2;++i) { allocation=0;fail_allocation=i;assert(lie_qwen_request_policy_create(&o,&ops,&c,&c.policy,NULL)==LIE_RESOURCE_LIMIT && !c.policy); }
    fail_allocation=0;create(&c,1000000,128,32768,1,1);c.reenter=1;
    uint32_t accepted=399;assert(lie_qwen_request_policy_grow(c.policy,0,257,0,UINT32_MAX,&accepted,NULL)==LIE_OK && accepted==1);
    lie_qwen_request_slot_status s={.phase=LIE_QWEN_REQUEST_SLOT_LIVE,.stream_id=0};assert(lie_qwen_request_policy_set_slot(c.policy,0,&s,NULL)==LIE_OK);
    assert(lie_qwen_request_policy_set_slot(c.policy,1,&s,NULL)==LIE_INVALID);
    lie_qwen_request_slot_status actual;assert(lie_qwen_request_policy_slot(c.policy,1,&actual,NULL)==LIE_OK && actual.phase==LIE_QWEN_REQUEST_SLOT_FREE);
    unsigned events=c.event_count;assert(lie_qwen_request_policy_shrink(c.policy,0,0,NULL)==LIE_INVALID && c.event_count==events);
    s.phase=LIE_QWEN_REQUEST_SLOT_RETIRED;assert(lie_qwen_request_policy_set_slot(c.policy,0,&s,NULL)==LIE_OK);
    c.loan=1;assert(lie_qwen_request_policy_shrink(c.policy,0,0,NULL)==LIE_INVALID && c.view[0].capacity==8192);
    c.loan=0;assert(lie_qwen_request_policy_shrink(c.policy,0,0,NULL)==LIE_OK && c.view[0].capacity==256);
    accepted=399;events=c.event_count;
    assert(lie_qwen_request_policy_grow(c.policy,5,500,0,UINT32_MAX,&accepted,NULL)==LIE_INVALID && accepted==399);
    assert(lie_qwen_request_policy_grow(c.policy,0,500,2,UINT32_MAX,&accepted,NULL)==LIE_INVALID && accepted==399);
    assert(lie_qwen_request_policy_grow(c.policy,0,500,0,5,&accepted,NULL)==LIE_INVALID && accepted==399);
    assert(c.event_count==events);
    uint32_t invalid[]={0,5};assert(lie_qwen_request_policy_set_kept(c.policy,invalid,2,NULL)==LIE_INVALID);
    lie_qwen_request_policy_status snapshot;assert(lie_qwen_request_policy_snapshot(c.policy,&snapshot,NULL)==LIE_OK && snapshot.kept_entries==0);
    c.view[0].capacity=1;accepted=399;assert(lie_qwen_request_policy_grow(c.policy,0,2000,0,UINT32_MAX,&accepted,NULL)==LIE_INVALID && accepted==399);
    c.view[0].capacity=256;
    pthread_t t;assert(!pthread_create(&t,NULL,foreign,&c) && !pthread_join(t,NULL));
    close_context(&c);
    assert(lie_qwen_request_policy_close(NULL,NULL)==LIE_INVALID);
    create(&c,1000000,128,32768,1,1);
    for(uint32_t i=0;i<5;++i) { uint32_t at=399;assert(lie_qwen_request_policy_acquire(c.policy,&at,NULL)==LIE_OK && at==4-i); }
    accepted=399;assert(lie_qwen_request_policy_acquire(c.policy,&accepted,NULL)==LIE_RESOURCE_LIMIT && accepted==399);close_context(&c);
    puts("Qwen request policy ownership, allocation, loan and reentrancy controls passed");
}

static uint32_t current_case,records;
static void begin_record(const char *operation) { printf("%s{\"case\":%u,\"operation\":\"%s\"",records++?",":"",current_case,operation); }
static void dump(context *c,lie_status result,uint32_t value,const uint32_t *done,uint32_t count) {
    lie_qwen_request_policy_status s;assert(lie_qwen_request_policy_snapshot(c->policy,&s,NULL)==LIE_OK);
    printf(",\"status\":%u,\"value\":%u,\"held\":%"PRIu64",\"waits\":%"PRIu64",\"ends\":%"PRIu64",\"free\":%u,\"kept\":%u,\"states\":[",result,value,s.gate.held_bytes,s.gate.waits,s.gate.ends,s.free_slots,s.kept_entries);
    for(uint32_t i=0;i<5;++i) {
        lie_qwen_request_slot_status st;assert(lie_qwen_request_policy_slot(c->policy,i,&st,NULL)==LIE_OK);lie_qwen_request_policy_view *v=c->view+i;
        printf("%s[%u,%u,%u,%u,%"PRIu64",%u,%u,%u,%u,%u,%"PRIu64"]",i?",":"",v->capacity,v->limit,v->position,v->mtp_length,v->accounted_bytes,c->version[i],st.phase,st.drafts,st.done,st.waiting,st.stream_id);
    }
    fputs("],\"events\":[",stdout);
    for(uint32_t i=0;i<c->event_count;++i)printf("%s[%u,%u,%"PRIu64"]",i?",":"",c->events[i].kind,c->events[i].slot,c->events[i].value);
    fputs("],\"terminated\":[",stdout);for(uint32_t i=0;i<count;++i)printf("%s%u",i?",":"",done[i]);fputs("]}",stdout);c->event_count=0;
}
static void init_record(context *c,uint64_t room,uint64_t reserve,uint32_t limit,uint32_t cuda,uint32_t querying) {
    create(c,room,reserve,limit,cuda,querying);begin_record("init");
    printf(",\"room\":%"PRIu64",\"reserve\":%"PRIu64",\"limit\":%u,\"cuda\":%u,\"querying\":%u",room,reserve,limit,cuda,querying);dump(c,LIE_OK,0,NULL,0);
}
static void slot_record(context *c,uint32_t at,lie_qwen_request_slot_phase phase,uint64_t sid,uint32_t drafts,uint32_t is_done) {
    lie_qwen_request_slot_status s={phase,drafts,is_done,0,sid};begin_record("slot");printf(",\"index\":%u,\"phase\":%u,\"sid\":%"PRIu64",\"drafts\":%u,\"done\":%u",at,phase,sid,drafts,is_done);
    lie_status r=lie_qwen_request_policy_set_slot(c->policy,at,&s,NULL);assert(r==LIE_OK);dump(c,r,0,NULL,0);
}
static void grow_record(context *c,uint32_t at,uint64_t needed,uint32_t alone,uint32_t protect) {
    uint32_t accepted=399;begin_record("grow");printf(",\"index\":%u,\"needed\":%"PRIu64",\"alone\":%u,\"protect\":%u",at,needed,alone,protect);
    lie_status r=lie_qwen_request_policy_grow(c->policy,at,needed,alone,protect,&accepted,NULL);dump(c,r,accepted,NULL,0);
}
static void kept_record(context *c,const uint32_t *indices,uint32_t n) {
    begin_record("kept");fputs(",\"indices\":[",stdout);for(uint32_t i=0;i<n;++i)printf("%s%u",i?",":"",indices[i]);fputs("]",stdout);
    lie_status r=lie_qwen_request_policy_set_kept(c->policy,indices,n,NULL);assert(r==LIE_OK);dump(c,r,0,NULL,0);
}
static void position_record(context *c,uint32_t at,uint32_t pos,uint32_t mtp) {
    begin_record("position");printf(",\"index\":%u,\"position\":%u,\"mtp\":%u",at,pos,mtp);c->view[at].position=pos;c->view[at].mtp_length=mtp;dump(c,LIE_OK,0,NULL,0);
}
static void available_record(context *c,uint64_t available) {
    begin_record("available");printf(",\"available\":%"PRIu64,available);c->available=available;dump(c,LIE_OK,0,NULL,0);
}
static void fault_record(context *c,uint32_t resize_error,uint32_t reset_error,uint32_t empty_error,uint32_t live_error) {
    begin_record("fault");printf(",\"faults\":[%u,%u,%u,%u]",resize_error,reset_error,empty_error,live_error);
    c->resize_fault=resize_error;c->reset_fault=reset_error;c->empty_fault=empty_error;c->live_fault=live_error;dump(c,LIE_OK,0,NULL,0);
}
static void shrink_record(context *c,uint32_t at,uint32_t force) {
    begin_record("shrink");printf(",\"index\":%u,\"force\":%u",at,force);lie_status r=lie_qwen_request_policy_shrink(c->policy,at,force,NULL);dump(c,r,0,NULL,0);
}
static void finish_record(context *c,uint32_t at) {
    begin_record("finish");printf(",\"index\":%u",at);lie_status r=lie_qwen_request_policy_finish(c->policy,at,NULL);dump(c,r,0,NULL,0);
}
static void room_record(context *c) {
    begin_record("room");const uint32_t *done=NULL;uint32_t count=399;lie_status r=lie_qwen_request_policy_make_room(c->policy,&done,&count,NULL);
    dump(c,r,count,done,r==LIE_OK?count:0);
}
static void acquire_record(context *c) {
    begin_record("acquire");uint32_t at=399;lie_status r=lie_qwen_request_policy_acquire(c->policy,&at,NULL);dump(c,r,at,NULL,0);
}
static void clip_record(context *c,uint32_t cap,uint32_t prompt,uint32_t depth,uint32_t requested) {
    begin_record("clip");printf(",\"capacity\":%u,\"prompt\":%u,\"depth\":%u,\"requested\":%u",cap,prompt,depth,requested);
    uint32_t actual=399;lie_status r=lie_qwen_request_policy_output_limit(cap,prompt,depth,requested,&actual,NULL);dump(c,r,actual,NULL,0);
}
static void trace(void) {
    context c;fputs("[",stdout);
    for(current_case=0;current_case<17;++current_case) {
        uint64_t room=current_case==1?300000:current_case==4?100000:(current_case==5 || current_case==16)?0:current_case==14?10:UINT64_C(5000000);
        init_record(&c,room,128,current_case==11?64:32768,current_case!=12,current_case!=12);
        switch(current_case) {
        case 0:
            acquire_record(&c);slot_record(&c,4,LIE_QWEN_REQUEST_SLOT_LIVE,0,0,0);grow_record(&c,4,1001,0,UINT32_MAX);
            grow_record(&c,4,8192,0,UINT32_MAX);grow_record(&c,4,UINT64_MAX,0,UINT32_MAX);finish_record(&c,4);
            shrink_record(&c,4,0);shrink_record(&c,4,1);acquire_record(&c);break;
        case 1: {
            slot_record(&c,0,LIE_QWEN_REQUEST_SLOT_RETIRED,0,0,1);grow_record(&c,0,500,0,UINT32_MAX);uint32_t kept[]={0,0};kept_record(&c,kept,2);
            slot_record(&c,4,LIE_QWEN_REQUEST_SLOT_RESERVED,1,0,0);grow_record(&c,4,500,0,UINT32_MAX);acquire_record(&c);break;
        }
        case 2: {
            for(uint32_t i=0;i<4;++i) { slot_record(&c,i,LIE_QWEN_REQUEST_SLOT_RETIRED,i,0,0);grow_record(&c,i,500,0,UINT32_MAX); }
            slot_record(&c,1,LIE_QWEN_REQUEST_SLOT_FILLING,1,0,1);slot_record(&c,2,LIE_QWEN_REQUEST_SLOT_LIVE,2,0,1);slot_record(&c,4,LIE_QWEN_REQUEST_SLOT_RESERVED,4,0,0);
            uint32_t kept[]={4,0,1,2,3,0};kept_record(&c,kept,6);available_record(&c,0);
            grow_record(&c,4,500,0,0);grow_record(&c,4,500,1,0);acquire_record(&c);break;
        }
        case 3:
            available_record(&c,0);grow_record(&c,0,500,0,UINT32_MAX);grow_record(&c,0,500,1,UINT32_MAX);break;
        case 4: case 5:
            slot_record(&c,0,LIE_QWEN_REQUEST_SLOT_LIVE,2,0,0);slot_record(&c,1,LIE_QWEN_REQUEST_SLOT_LIVE,9,0,0);slot_record(&c,2,LIE_QWEN_REQUEST_SLOT_LIVE,5,0,0);
            position_record(&c,0,current_case==5?5:250,0);position_record(&c,1,250,0);position_record(&c,2,250,0);room_record(&c);
            if(current_case==5) { position_record(&c,0,250,0);room_record(&c); }
            acquire_record(&c);acquire_record(&c);break;
        case 6:
            slot_record(&c,0,LIE_QWEN_REQUEST_SLOT_LIVE,UINT64_MAX,4,0);grow_record(&c,0,500,0,UINT32_MAX);position_record(&c,0,4096,8188);room_record(&c);break;
        case 7:
            slot_record(&c,0,LIE_QWEN_REQUEST_SLOT_RETIRED,0,0,0);grow_record(&c,0,500,0,UINT32_MAX);fault_record(&c,0,1,0,0);shrink_record(&c,0,0);
            fault_record(&c,1,0,0,0);shrink_record(&c,0,0);fault_record(&c,0,0,0,0);shrink_record(&c,0,0);shrink_record(&c,0,1);break;
        case 8:
            fault_record(&c,1,0,0,0);grow_record(&c,0,500,0,UINT32_MAX);fault_record(&c,0,0,0,0);grow_record(&c,0,500,0,UINT32_MAX);
            fault_record(&c,0,0,1,0);grow_record(&c,0,9000,0,UINT32_MAX);fault_record(&c,0,0,0,0);grow_record(&c,0,9000,0,UINT32_MAX);break;
        case 9:
            slot_record(&c,0,LIE_QWEN_REQUEST_SLOT_LIVE,0,0,0);fault_record(&c,2,0,0,0);grow_record(&c,0,500,0,UINT32_MAX);
            fault_record(&c,0,0,0,0);finish_record(&c,0);break;
        case 10: {
            fault_record(&c,0,0,0,1);grow_record(&c,0,500,0,UINT32_MAX);fault_record(&c,0,0,0,0);
            slot_record(&c,1,LIE_QWEN_REQUEST_SLOT_RETIRED,1,0,0);grow_record(&c,1,500,0,UINT32_MAX);uint32_t kept[]={1};kept_record(&c,kept,1);
            available_record(&c,0);fault_record(&c,0,1,0,0);grow_record(&c,0,500,0,UINT32_MAX);fault_record(&c,0,0,0,0);grow_record(&c,0,500,1,UINT32_MAX);break;
        }
        case 11:
            grow_record(&c,0,UINT64_MAX,0,UINT32_MAX);shrink_record(&c,0,1);clip_record(&c,64,0,6,100);clip_record(&c,64,57,6,1);break;
        case 12:
            grow_record(&c,0,500,0,UINT32_MAX);shrink_record(&c,0,0);grow_record(&c,0,10000,0,UINT32_MAX);break;
        case 13:
            clip_record(&c,1024,0,6,0);clip_record(&c,1024,250,6,1);clip_record(&c,1024,250,6,UINT32_MAX);
            clip_record(&c,1024,1016,6,100);clip_record(&c,1024,1017,6,1);clip_record(&c,1024,UINT32_MAX,6,1);
            clip_record(&c,1024,1,UINT32_MAX,1);clip_record(&c,0,0,0,0);break;
        case 14:
            grow_record(&c,0,500,0,UINT32_MAX);grow_record(&c,0,500,1,UINT32_MAX);shrink_record(&c,0,0);break;
        case 15: {
            acquire_record(&c);acquire_record(&c);acquire_record(&c);slot_record(&c,4,LIE_QWEN_REQUEST_SLOT_LIVE,3,0,1);grow_record(&c,4,500,0,UINT32_MAX);
            uint32_t kept[]={4};kept_record(&c,kept,1);finish_record(&c,4);finish_record(&c,4);finish_record(&c,3);finish_record(&c,3);
            available_record(&c,0);grow_record(&c,2,500,0,UINT32_MAX);acquire_record(&c);break;
        }
        case 16:
            slot_record(&c,0,LIE_QWEN_REQUEST_SLOT_LIVE,2,0,0);slot_record(&c,1,LIE_QWEN_REQUEST_SLOT_LIVE,9,0,0);slot_record(&c,2,LIE_QWEN_REQUEST_SLOT_LIVE,5,0,0);
            position_record(&c,0,250,0);position_record(&c,1,250,0);position_record(&c,2,250,0);
            fault_record(&c,0,1,0,0);room_record(&c);fault_record(&c,0,0,0,0);room_record(&c);break;
        }
        close_context(&c);
    }
    fputs("]\n",stdout);
}
int main(int argc,char **argv) {
    if(argc==2 && !strcmp(argv[1],"--trace")) { trace();return 0; }
    assert(argc==1);controls();return 0;
}
