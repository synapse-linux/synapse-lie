/* SPDX-License-Identifier: MIT */
/* Controlled I/O readiness + independent clock oracle. NOT-INFERENCE. */
#include "lie/core.h"
#include "lie/core_checkpoint.h"
#include "fake_executor.h"
#include "preparation_fixture.h"
#include <assert.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
static atomic_uint_fast64_t now_ns;
int __real_clock_gettime(clockid_t clock,struct timespec *out);
int __wrap_clock_gettime(clockid_t clock,struct timespec *out);
int __wrap_clock_gettime(clockid_t clock,struct timespec *out) {
    /* Keep the deterministic prepared-phase wall-clock oracle independent
     * from the optional owner-thread CPU diagnostic. */
    if (clock==CLOCK_THREAD_CPUTIME_ID) return __real_clock_gettime(clock,out);
    assert(clock==CLOCK_MONOTONIC);
    uint64_t n=atomic_load(&now_ns);
    out->tv_sec=(time_t)(n/1000000000);out->tv_nsec=(long)(n%1000000000);return 0;
}
static void tick(void) {struct timespec t={0,1000000};nanosleep(&t,NULL);}
static lie_core_info info(lie_core *c) {lie_core_info i;lie_core_snapshot(c,&i);return i;}
static lie_throughput_info rates(lie_core *c) {
    lie_throughput_info i;lie_throughput_info_init(&i);
    assert(lie_core_throughput_snapshot(c,&i,NULL)==LIE_OK);return i;
}
static void wait_state(lie_core *c,lie_core_state state) {
    for(unsigned n=0;n<3000;++n){if(info(c).state==state)return;tick();}
    assert(!"core state deadline");
}
static lie_core *start_core(unsigned slots,bool stale,bool cache,unsigned ahead,const char *bank) {
    preparation_fixture_reset(slots,stale);atomic_store(&now_ns,100);
    if(ahead)preparation_fixture_lookahead(ahead==2);
    lie_core_options o={.model_path=":fixture:",.context=128,.chunk=4,.max_active=slots>2?slots:2};
    if(ahead)o.max_active=4;
    if(cache){o.prefix_cache_bytes=1048576;lie_cache_policy_init(&o.cache_policy);
        o.cache_policy.enabled=true;o.cache_policy.capture_finish=true;o.cache_policy.min_tokens=1;
        if(ahead){o.cache_policy.cold_max_tokens=2;o.cache_policy.continued_interval_tokens=4;
            o.cache_policy.boundary_trim_tokens=o.cache_policy.boundary_align_tokens=0;}}
    lie_steering_model_options steering;lie_steering_model_options_init(&steering);steering.file=bank;
    lie_core *c=bank?lie_core_create_steered(&o,&steering):lie_core_create(&o);
    assert(c);wait_state(c,LIE_READY);
    assert(lie_core_diagnostics_enable(c,true,NULL)==LIE_OK);return c;
}
static lie_core *start_options(unsigned slots,bool stale,bool cache,unsigned ahead) {
    return start_core(slots,stale,cache,ahead,NULL);
}
static lie_core *start_config(unsigned slots,bool stale,bool cache) {
    return start_options(slots,stale,cache,0);
}
static lie_core *start(unsigned slots,bool stale){return start_config(slots,stale,false);}
static lie_job *submit_count(lie_core *c,int32_t tag,size_t count) {
    int32_t tokens[16]={0,tag,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
    assert(count>=2&&count<=16);
    lie_core_request r;lie_core_request_init(&r);r.kind=LIE_INPUT_TOKENS;
    r.tokens=tokens;r.token_count=count;r.max_tokens=1;
    lie_job *j=NULL;assert(!lie_core_submit(c,&r,&j));return j;
}
static lie_job *submit(lie_core *c,int32_t tag) {return submit_count(c,tag,4);}
static void submitted(unsigned tag) {
    for(unsigned n=0;n<3000;++n){if(preparation_fixture_submitted(tag))return;tick();}
    assert(!"preparation admission deadline");
}
static lie_job_info retired(lie_job *j,lie_job_finish finish) {
    lie_job_info i;
    for(unsigned n=0;n<3000;++n) {
        lie_job_snapshot(j,&i);
        if(i.retired){assert(i.finish==finish);return i;}
        tick();
    }
    assert(!"job retirement deadline");return (lie_job_info){0};
}
static void stop(lie_core *c) {lie_core_stop(c);wait_state(c,LIE_STOPPED);lie_core_destroy(c);}
static void overlap(lie_schedule_mode mode) {
    lie_core *c=start(2,false);
    assert(lie_core_set_schedule_mode(c,mode,NULL)==LIE_OK);
    lie_job *a=submit(c,1);submitted(1);
    atomic_store(&now_ns,120);lie_job *b=submit(c,2);submitted(2);
    for(unsigned n=0;n<20;++n)tick();
    unsigned polls=preparation_fixture_polls();
    for(unsigned n=0;n<20;++n)tick();
    assert(preparation_fixture_polls()==polls); /* No polling spin/thread per request. */
    lie_preparation_info prepared;lie_preparation_info_init(&prepared);
    assert(lie_core_preparation_snapshot(c,&prepared,NULL)==LIE_OK&&prepared.available&&
           prepared.timing_valid&&prepared.tickets==2&&prepared.io_outstanding==2&&prepared.submitted==2);
    lie_throughput_info p=rates(c);double rate=42;
    assert(p.prefill.scope==LIE_TIMING_PREPARED_PHASES&&p.prefill.active==2);
    assert(!p.prefill.calls&&!lie_throughput_rate(&p.prefill,false,&rate)&&rate==42);
    atomic_store(&now_ns,200);preparation_fixture_complete(2,false);
    lie_job_info bi=retired(b,LIE_FINISH_LENGTH);
    assert(bi.prefill_tokens==4&&bi.prefill_calls==1&&bi.output_tokens==1);
    assert(bi.prefill_ns==80&&bi.timing_valid&&bi.prefill_timing_scope==LIE_TIMING_PREPARED_PHASES);
    lie_job_info ai;lie_job_snapshot(a,&ai);assert(!ai.prefill_calls&&!ai.output_tokens);
    p=rates(c);assert(p.prefill.active==1&&!p.prefill.calls); /* Cohort still pending. */
    assert(fake_calls_snapshot().decode==1); /* Decode advanced while peer I/O was held. */
    atomic_store(&now_ns,400);preparation_fixture_complete(1,false);
    ai=retired(a,LIE_FINISH_LENGTH);p=rates(c);
    assert(ai.prefill_ns==300&&ai.timing_valid);
    assert(p.prefill.calls==2&&p.prefill.tokens==8&&p.prefill.duration_ns==300);
    assert(!p.prefill.active&&p.prefill.valid&&p.prefill.duration_ns<ai.prefill_ns+bi.prefill_ns);
    assert(lie_throughput_rate(&p.prefill,false,&rate)&&rate==8e9/300);
    lie_diagnostics_info d;lie_diagnostics_info_init(&d);
    assert(lie_core_diagnostics_snapshot(c,&d,NULL)==LIE_OK&&d.valid);
    assert(d.prefill.duration_ns==0&&d.prefill.calls==2); /* Union is not owner service. */
    lie_job_release(a);lie_job_release(b);stop(c);
}
static void four_rows(void) {
    lie_core *c=start(4,false);lie_job *jobs[4];
    /* This control requires four simultaneous cold preparations. */
    assert(lie_core_set_schedule_mode(c,LIE_SCHEDULE_FAIR,NULL)==LIE_OK);
    for(unsigned i=0;i<4;++i){jobs[i]=submit(c,(int32_t)i+1);submitted(i+1);}
    assert(rates(c).prefill.active==4);
    uint64_t sum=0;
    for(unsigned i=0;i<4;++i) {
        atomic_store(&now_ns,200+i*100);
        preparation_fixture_complete(4-i,false);
        sum+=retired(jobs[3-i],LIE_FINISH_LENGTH).prefill_ns;
        lie_job_release(jobs[3-i]);
    }
    lie_throughput_info p=rates(c);
    assert(p.prefill.calls==4&&p.prefill.tokens==16&&p.prefill.duration_ns==400&&sum==1000);
    stop(c);
}
static void cancel_and_drain(bool late_failure) {
    lie_core *c=start(1,false);lie_job *a=submit(c,3);submitted(3);
    atomic_store(&now_ns,200);lie_job_cancel(a);
    lie_job_info ai=retired(a,LIE_FINISH_CANCEL);
    assert(ai.prefill_ns==100&&!ai.prefill_calls&&!ai.output_tokens);
    assert(fake_calls_snapshot().close==1&&preparation_fixture_outstanding()==1);
    lie_job_release(a); /* Input and sequence gone; retained I/O must be independent. */
    if(!late_failure)lie_core_stop(c);
    for(unsigned n=0;n<20;++n)tick();
    assert(info(c).state!=LIE_STOPPED&&preparation_fixture_outstanding()==1);
    atomic_store(&now_ns,300);preparation_fixture_complete(3,late_failure);
    if(late_failure) {
        wait_state(c,LIE_FAILED);assert(strstr(info(c).error,"I/O failure"));
        lie_core_stop(c);
    }
    wait_state(c,LIE_STOPPED);
    assert(!preparation_fixture_outstanding());
    lie_throughput_info p=rates(c);
    assert(!p.prefill.valid&&p.prefill.failed_calls==1&&p.prefill.duration_ns==100);
    lie_core_destroy(c);
}
static void chunks(void) {
    lie_core *c=start(2,false);
    assert(lie_core_set_prefill_chunk(c,2,NULL)==LIE_OK);
    lie_job *a=submit(c,6);submitted(6);
    /* Later settings cannot change this pending job's physical frontier. */
    assert(lie_core_set_prefill_chunk(c,4,NULL)==LIE_OK);
    atomic_store(&now_ns,200);preparation_fixture_complete(6,false);
    for(unsigned n=0;n<3000&&preparation_fixture_submitted(6)!=2;++n)tick();
    assert(preparation_fixture_submitted(6)==2);
    lie_job_info ai;lie_job_snapshot(a,&ai);assert(ai.prefill_tokens==2&&!ai.output_tokens);
    atomic_store(&now_ns,300);preparation_fixture_complete(6,false);
    ai=retired(a,LIE_FINISH_LENGTH);
    assert(ai.prefill_tokens==4&&ai.prefill_calls==2&&ai.prefill_ns==200);
    lie_throughput_info p=rates(c);assert(p.prefill.tokens==4&&p.prefill.duration_ns==200);
    lie_job_release(a);stop(c);
}
static void capacity_and_stale(bool stale) {
    lie_core *c=start(1,stale);
    /* Exercise the provider's one-ticket limit with two admitted peers. */
    if(!stale)assert(lie_core_set_schedule_mode(c,LIE_SCHEDULE_FAIR,NULL)==LIE_OK);
    lie_job *a=submit(c,4);submitted(4);
    lie_job *b=stale?NULL:submit(c,5);
    if(b) {
        for(unsigned n=0;n<3000&&fake_calls_snapshot().create!=2;++n)tick();
        assert(fake_calls_snapshot().create==2&&!preparation_fixture_submitted(5));
    }
    atomic_store(&now_ns,200);preparation_fixture_complete(4,false);
    retired(a,stale?LIE_FINISH_BACKEND:LIE_FINISH_LENGTH);
    if(stale) {
        wait_state(c,LIE_FAILED);assert(!fake_calls_snapshot().prefill);
        assert(rates(c).prefill.failed_calls==1);
    } else {
        submitted(5);atomic_store(&now_ns,300);preparation_fixture_complete(5,false);
        retired(b,LIE_FINISH_LENGTH);lie_job_release(b);
        assert(rates(c).prefill.calls==2&&rates(c).prefill.valid);
    }
    lie_job_release(a);stop(c);
}
static void queued_cancel_while_full(lie_schedule_mode mode,unsigned slots) {
    fprintf(stderr,"queued cancellation with held I/O: %s, %u active slots\n",
            mode==LIE_SCHEDULE_SWEEP?"sweep":"fair",slots);
    preparation_fixture_reset(slots,false);atomic_store(&now_ns,100);
    lie_core_options o={.model_path=":fixture:",.context=128,.chunk=4,.max_active=slots};
    lie_core *c=lie_core_create(&o);assert(c);wait_state(c,LIE_READY);
    assert(lie_core_set_schedule_mode(c,mode,NULL)==LIE_OK);
    lie_job *a=submit(c,1);submitted(1);
    lie_job *b=slots==2?submit(c,2):NULL;if(b)submitted(2);
    /* All numerical slots are waiting on independent reads. A live FIFO
     * head must not hide cancellation of later, unstarted requests. */
    lie_job *head=submit(c,3);
    lie_job *cancelled=submit(c,4);
    lie_job *released=submit(c,5);
    lie_job_cancel(cancelled);lie_job_release(released);
    lie_job_info i=retired(cancelled,LIE_FINISH_CANCEL);
    assert(!i.prefill_calls&&!i.output_tokens);
    for(unsigned n=0;n<3000&&info(c).queued!=1;++n)tick();
    lie_core_info ci=info(c);
    assert(ci.active==slots&&ci.queued==1&&ci.cancelled_requests==2);
    assert(fake_calls_snapshot().create==slots&&!fake_calls_snapshot().prefill);
    assert(preparation_fixture_outstanding()==slots);
    for(unsigned n=0;n<20;++n)tick();
    unsigned polls=preparation_fixture_polls();
    for(unsigned n=0;n<20;++n)tick();
    assert(preparation_fixture_polls()==polls); /* Sleep after retirement. */
    lie_job_release(cancelled);
    preparation_fixture_complete(1,false);retired(a,LIE_FINISH_LENGTH);
    submitted(3); /* The surviving FIFO head still progresses normally. */
    preparation_fixture_complete(3,false);retired(head,LIE_FINISH_LENGTH);
    if(b){preparation_fixture_complete(2,false);retired(b,LIE_FINISH_LENGTH);lie_job_release(b);}
    assert(fake_calls_snapshot().create==slots+1);
    lie_job_release(a);lie_job_release(head);stop(c);
}
static void shutdown_checkpoint(void) {
    lie_core *c=start_config(2,false,true);
    assert(lie_core_set_prefill_chunk(c,2,NULL)==LIE_OK);
    lie_job *a=submit(c,7);submitted(7);
    atomic_store(&now_ns,200);preparation_fixture_complete(7,false);
    for(unsigned n=0;n<3000&&preparation_fixture_submitted(7)!=2;++n)tick();
    assert(preparation_fixture_submitted(7)==2&&!fake_calls_snapshot().capture);
    lie_core_stop(c);retired(a,LIE_FINISH_CANCEL);
    assert(fake_calls_snapshot().capture==1); /* Last completed frontier survives stop. */
    assert(preparation_fixture_outstanding()==1&&info(c).state!=LIE_STOPPED);
    lie_job_release(a);preparation_fixture_complete(7,false);
    wait_state(c,LIE_STOPPED);lie_core_destroy(c);
}
static void wait_submitted(unsigned tag,unsigned count) {
    for(unsigned n=0;n<3000&&preparation_fixture_submitted(tag)!=count;++n)tick();
    assert(preparation_fixture_submitted(tag)==count);
}
static void wait_forward(void) {
    for(unsigned n=0;n<3000&&!preparation_fixture_forward_waiting();++n)tick();
    assert(preparation_fixture_forward_waiting());
}
static void lookahead_overlap(void) {
    lie_core *c=start_options(2,false,false,2);
    assert(lie_core_set_prefill_chunk(c,2,NULL)==LIE_OK);
    lie_job *a=submit_count(c,8,8);submitted(8);
    assert(lie_core_set_prefill_chunk(c,4,NULL)==LIE_OK); /* Current plan keeps chunk2. */
    preparation_fixture_hold_forward(true);
    atomic_store(&now_ns,200);preparation_fixture_complete(8,false);wait_forward();
    /* Hint exists before current numerical work completes; no additional
     * inference owner. Its read is immediately ready in this controlled case. */
    assert(preparation_fixture_hints(8)==1&&preparation_fixture_submitted(8)==2);
    assert(preparation_fixture_promotions(8)==0);
    atomic_store(&now_ns,300);preparation_fixture_hold_forward(false);
    lie_job_info i=retired(a,LIE_FINISH_LENGTH);
    assert(i.prefill_calls==4&&i.prefill_tokens==8&&i.prefill_ns==200&&i.timing_valid);
    assert(preparation_fixture_promotions(8)==3&&preparation_fixture_submitted(8)==4);
    /* Counting the speculative phase again would give 300, not 200. */
    lie_throughput_info p=rates(c);
    assert(p.prefill.calls==4&&p.prefill.duration_ns==200&&p.prefill.valid);
    lie_diagnostics_info d;lie_diagnostics_info_init(&d);
    assert(lie_core_diagnostics_snapshot(c,&d,NULL)==LIE_OK&&d.prefill.duration_ns==100);
    lie_job_release(a);stop(c);
}
static void lookahead_cancel(bool stale) {
    lie_core *c=start_options(2,stale,false,1);
    assert(lie_core_set_prefill_chunk(c,2,NULL)==LIE_OK);
    lie_job *a=submit(c,9);submitted(9);
    if(!stale)preparation_fixture_hold_forward(true);
    atomic_store(&now_ns,200);preparation_fixture_complete(9,false);
    if(!stale) {
        wait_forward();assert(preparation_fixture_hints(9)==1);
        lie_job_cancel(a);atomic_store(&now_ns,300);preparation_fixture_hold_forward(false);
    }
    retired(a,stale?LIE_FINISH_BACKEND:LIE_FINISH_CANCEL);lie_job_release(a);
    assert(preparation_fixture_hints(9)==1&&preparation_fixture_outstanding()==1);
    /* No sequence/input remains, but an issued hint still owns its I/O. */
    preparation_fixture_complete(9,true);wait_state(c,LIE_FAILED);
    stop(c);
}
static void lookahead_capacity_and_priority(unsigned slots) {
    lie_core *c=start_options(slots,false,false,1);
    if(slots==2)assert(lie_core_set_schedule_mode(c,LIE_SCHEDULE_FAIR,NULL)==LIE_OK);
    assert(lie_core_set_prefill_chunk(c,2,NULL)==LIE_OK);
    lie_job *a=submit(c,10);submitted(10);
    lie_job *b=slots==2?submit_count(c,11,2):NULL;
    if(b)submitted(11);
    atomic_store(&now_ns,200);preparation_fixture_complete(10,false);
    wait_submitted(10,2);
    /* Full capacity declines only speculation. Current demand still works. */
    assert(!preparation_fixture_hints(10));
    assert(preparation_fixture_hint_attempts(10)==1);
    if(b){preparation_fixture_complete(11,false);retired(b,LIE_FINISH_LENGTH);lie_job_release(b);}
    atomic_store(&now_ns,300);preparation_fixture_complete(10,false);
    retired(a,LIE_FINISH_LENGTH);lie_job_release(a);stop(c);
}
static void lookahead_demand_first(void) {
    lie_core *c=start_options(2,false,false,1);
    assert(lie_core_set_schedule_mode(c,LIE_SCHEDULE_FAIR,NULL)==LIE_OK);
    assert(lie_core_set_prefill_chunk(c,2,NULL)==LIE_OK);
    lie_job *a=submit(c,13);submitted(13);
    lie_job *b=submit_count(c,14,2);submitted(14);
    lie_job *waiting=submit_count(c,15,2);
    for(unsigned n=0;n<3000&&fake_calls_snapshot().create!=3;++n)tick();
    assert(fake_calls_snapshot().create==3&&!preparation_fixture_submitted(15));
    atomic_store(&now_ns,200);preparation_fixture_complete(13,false);
    submitted(15);
    /* The core declines to request any hint while the third row needs its
     * current chunk. This is owner fairness, not a provider queue refusal. */
    assert(!preparation_fixture_hint_attempts(13));
    preparation_fixture_complete(14,false);retired(b,LIE_FINISH_LENGTH);
    preparation_fixture_complete(15,false);retired(waiting,LIE_FINISH_LENGTH);
    wait_submitted(13,2);preparation_fixture_complete(13,false);retired(a,LIE_FINISH_LENGTH);
    lie_job_release(a);lie_job_release(b);lie_job_release(waiting);stop(c);
}
static void lookahead_boundaries(void) {
    lie_core *c=start_options(2,false,true,1);
    assert(lie_core_set_prefill_chunk(c,2,NULL)==LIE_OK);
    lie_job *a=submit_count(c,12,8);submitted(12);
    for(unsigned chunk=1;chunk<=2;++chunk) {
        atomic_store(&now_ns,100+chunk*100);preparation_fixture_complete(12,false);
        wait_submitted(12,chunk+1);
        /* cold_max_tokens=2 is a prompt-size eligibility ceiling, not a
         * checkpoint at token2 in this eight-token request. Lookahead from2
         * to4 is permitted; crossing the continued capture at4 is refused. */
        assert(preparation_fixture_hints(12)==1);
    }
    assert(fake_calls_snapshot().capture==1); /* Continued4; no cold capture. */
    preparation_fixture_hold_forward(true);preparation_fixture_complete(12,false);wait_forward();
    assert(preparation_fixture_hints(12)==2&&preparation_fixture_submitted(12)==4);
    preparation_fixture_hold_forward(false);
    for(unsigned n=0;n<3000&&preparation_fixture_promotions(12)!=2;++n)tick();
    assert(preparation_fixture_promotions(12)==2);
    preparation_fixture_complete(12,false);
    lie_job_info i=retired(a,LIE_FINISH_LENGTH);
    assert(i.prefill_calls==4&&i.prefill_tokens==8);
    lie_job_release(a);stop(c);
}
static void lookahead_steering(void) {
    char bank[]="/tmp/lie-preparation-steering-XXXXXX";int fd=mkstemp(bank);assert(fd>=0);
    const unsigned char values[]={0,0,128,63,0,0,0,64,0,0,64,64,0,0,128,64};
    assert(write(fd,values,sizeof(values))==(ssize_t)sizeof(values)&&!close(fd));
    lie_core *c=start_core(2,false,false,1,bank);
    assert(lie_core_set_prefill_chunk(c,2,NULL)==LIE_OK);
    int32_t tokens[]={0,7,3,4,5,6,7,8};
    lie_core_request r;lie_core_request_init(&r);r.kind=LIE_INPUT_TOKENS;
    r.tokens=tokens;r.token_count=8;r.max_tokens=1;
    lie_steering_step steps[2]={{.position=2},{.position=5}};
    for(unsigned i=0;i<2;++i){lie_steering_settings_init(&steps[i].settings,true);steps[i].settings.ffn=(float)i+2;}
    lie_steering_schedule schedule={LIE_STEERING_SCHEDULE_ABI,sizeof(schedule),2,steps};
    lie_job *a=NULL;assert(!lie_core_submit_steering(c,&r,&schedule,&a));submitted(7);
    for(unsigned chunk=1;chunk<=5;++chunk) {
        atomic_store(&now_ns,100+chunk*100);preparation_fixture_complete(7,false);
        if(chunk<5)wait_submitted(7,chunk+1);
        if(chunk==1)assert(!preparation_fixture_hints(7));
        if(chunk==3)assert(preparation_fixture_hints(7)==1);
    }
    lie_job_info i=retired(a,LIE_FINISH_LENGTH);
    assert(i.prefill_calls==5&&i.prefill_tokens==8);
    assert(preparation_fixture_hints(7)==2&&preparation_fixture_promotions(7)==2);
    lie_steering_schedule_info applied={.abi_version=LIE_STEERING_SCHEDULE_ABI,.struct_bytes=sizeof(applied)};
    assert(lie_job_steering_schedule_snapshot(a,&applied,NULL)==LIE_OK&&applied.applied==2&&
           applied.results[0].actual_position==2&&applied.results[1].actual_position==5);
    lie_job_release(a);stop(c);assert(!unlink(bank));
}
static void checkpoint_replay_timing(bool cancel) {
    lie_core *c=start(2,false);
    int32_t tokens[]={0,1,3,4,5,6,7,8};
    lie_core_request r;lie_core_request_init(&r);
    r.kind=LIE_INPUT_TOKENS;r.tokens=tokens;r.token_count=4;r.max_tokens=1;
    lie_core_checkpoint_options options={.capture_prompt=true,.max_payload_bytes=0};
    lie_job *first=NULL;assert(!lie_core_submit_checkpoint(c,&r,&options,&first));submitted(1);
    atomic_store(&now_ns,200);preparation_fixture_complete(1,false);
    retired(first,LIE_FINISH_LENGTH);
    lie_core_checkpoint *prefix=NULL;
    assert(lie_job_prompt_checkpoint(first,&prefix,NULL)==LIE_OK);
    lie_job_release(first);
    options=(lie_core_checkpoint_options){.resume=prefix};r.token_count=8;
    lie_job *next=NULL;assert(!lie_core_submit_checkpoint(c,&r,&options,&next));
    lie_core_checkpoint_release(&prefix);wait_submitted(1,2);
    if(cancel) {
        lie_job_cancel(next);retired(next,LIE_FINISH_CANCEL);
        preparation_fixture_complete(1,false);
    }else {
        atomic_store(&now_ns,400);preparation_fixture_complete(1,false);
        wait_submitted(1,3);
        atomic_store(&now_ns,700);preparation_fixture_complete(1,false);
        lie_job_info done=retired(next,LIE_FINISH_LENGTH);
        assert(done.checkpoint_replayed_tokens==4&&done.checkpoint_replay_calls==1);
        assert(done.checkpoint_replay_ns==200&&done.prefill_tokens==4&&done.prefill_calls==1);
        assert(done.prefill_ns==300&&done.checkpoint_prefill_ns==300);
        assert(done.timing_valid&&done.prefill_timing_scope==LIE_TIMING_PREPARED_PHASES);
        /* Physical-work totals include the initial prompt, replay and suffix. */
        assert(rates(c).prefill.tokens==12);
    }
    lie_job_release(next);stop(c);
}
int main(void) {
    checkpoint_replay_timing(false);checkpoint_replay_timing(true);

    queued_cancel_while_full(LIE_SCHEDULE_SWEEP,1);
    queued_cancel_while_full(LIE_SCHEDULE_FAIR,1);
    queued_cancel_while_full(LIE_SCHEDULE_SWEEP,2);
    queued_cancel_while_full(LIE_SCHEDULE_FAIR,2);
    overlap(LIE_SCHEDULE_FAIR);overlap(LIE_SCHEDULE_SWEEP);four_rows();
    chunks();cancel_and_drain(false);cancel_and_drain(true);
    capacity_and_stale(false);capacity_and_stale(true);shutdown_checkpoint();
    lookahead_overlap();lookahead_cancel(false);lookahead_cancel(true);
    lookahead_capacity_and_priority(1);lookahead_capacity_and_priority(2);
    lookahead_demand_first();lookahead_boundaries();lookahead_steering();
    puts("core preparation: readiness, peer progress, overlap timing, capacity, stale plans and late I/O drain pass (CPU only)");
    return 0;
}
