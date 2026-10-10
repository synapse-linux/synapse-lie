/* SPDX-License-Identifier: MIT */
/* Controlled I/O readiness + independent clock oracle. NOT-INFERENCE. */
#include "lie/core.h"
#include "fake_executor.h"
#include "preparation_fixture.h"
#include <assert.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
static atomic_uint_fast64_t now_ns;
int __wrap_clock_gettime(clockid_t clock,struct timespec *out);
int __wrap_clock_gettime(clockid_t clock,struct timespec *out) {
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
static lie_core *start_config(unsigned slots,bool stale,bool cache) {
    preparation_fixture_reset(slots,stale);atomic_store(&now_ns,100);
    lie_core_options o={.model_path=":fixture:",.context=128,.chunk=4,.max_active=slots>2?slots:2};
    if(cache){o.prefix_cache_bytes=1048576;lie_cache_policy_init(&o.cache_policy);
        o.cache_policy.enabled=true;o.cache_policy.capture_finish=true;o.cache_policy.min_tokens=1;}
    lie_core *c=lie_core_create(&o);assert(c);wait_state(c,LIE_READY);
    assert(lie_core_diagnostics_enable(c,true,NULL)==LIE_OK);return c;
}
static lie_core *start(unsigned slots,bool stale){return start_config(slots,stale,false);}
static lie_job *submit(lie_core *c,int32_t tag) {
    int32_t tokens[]={0,tag,3,4};
    lie_core_request r;lie_core_request_init(&r);r.kind=LIE_INPUT_TOKENS;
    r.tokens=tokens;r.token_count=4;r.max_tokens=1;
    lie_job *j=NULL;assert(!lie_core_submit(c,&r,&j));return j;
}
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
    lie_core *c=start(1,stale);lie_job *a=submit(c,4);submitted(4);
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
int main(void) {
    overlap(LIE_SCHEDULE_FAIR);overlap(LIE_SCHEDULE_SWEEP);four_rows();
    chunks();cancel_and_drain(false);cancel_and_drain(true);
    capacity_and_stale(false);capacity_and_stale(true);shutdown_checkpoint();
    puts("core preparation: readiness, peer progress, overlap timing, capacity, stale plans and late I/O drain pass (CPU only)");
    return 0;
}
