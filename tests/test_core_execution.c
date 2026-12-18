/* SPDX-License-Identifier: MIT */
/* Common-core file/region/fence lifetimes only. NOT-INFERENCE. */
#include "lie/core.h"
#include "../src/core_execution.h"
#include <stdatomic.h>
#include "lie/region_execution.h"
#include "execution_fixture.h"
#include "fake_executor.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
static void pause_short(void) {struct timespec t={0,1000000};nanosleep(&t,NULL);}
static lie_core_info info(lie_core *c) {lie_core_info i;lie_core_snapshot(c,&i);return i;}
static lie_core_info wait_state(lie_core *c,lie_core_state state) {
    for(unsigned n=0;n<5000;++n) {lie_core_info i=info(c);if(i.state==state)return i;pause_short();}
    fprintf(stderr,"state=%u expected=%u error=%s\n",info(c).state,state,info(c).error);
    assert(!"core execution state deadline");return (lie_core_info){0};
}
static lie_core_expert_stream_info stream(lie_core *c) {
    lie_core_expert_stream_info i;lie_core_expert_stream_info_init(&i);
    assert(lie_core_expert_stream_snapshot(c,&i,NULL)==LIE_OK);return i;
}
static lie_core_options options(unsigned slots,bool cold) {
    lie_core_options o;lie_core_options_init(&o);o.model_path=":fixture:";
    o.context=128;o.chunk=4;o.max_active=2;o.prefix_cache_bytes=0;
    assert(lie_expert_stream_option(&o.expert_stream,"--ssd-streaming",NULL,NULL)==LIE_OK);
    char count[16];snprintf(count,sizeof(count),"%u",slots);
    if(slots)assert(lie_expert_stream_option(&o.expert_stream,"--ssd-streaming-cache-experts",count,NULL)==LIE_OK);
    if(cold)assert(lie_expert_stream_option(&o.expert_stream,"--ssd-streaming-cold",NULL,NULL)==LIE_OK);
    return o;
}
static lie_core *start(lie_core_options *o) {lie_core *c=lie_core_create(o);assert(c);wait_state(c,LIE_READY);return c;}
static lie_job *submit(lie_core *c,int32_t tag,unsigned count,unsigned output) {
    int32_t tokens[16]={0,tag,3,4,5,6,7,8,9,10,11,12,13,14,15,16};assert(count>=2&&count<=16);
    lie_core_request r;lie_core_request_init(&r);r.kind=LIE_INPUT_TOKENS;r.tokens=tokens;r.token_count=count;r.max_tokens=output;
    lie_job *j=NULL;assert(lie_core_submit(c,&r,&j)==0);return j;
}
static lie_job_info retired(lie_job *j,lie_job_finish finish) {
    for(unsigned n=0;n<5000;++n) {
        lie_job_info i;lie_job_snapshot(j,&i);if(i.retired) {
            if(i.finish!=finish)fprintf(stderr,"finish=%u expected=%u error=%s\n",i.finish,finish,i.error);
            assert(i.finish==finish);return i;
        }
        pause_short();
    }
    assert(!"core execution job retirement deadline");return (lie_job_info){0};
}
static void stopped(lie_core *c) {
    wait_state(c,LIE_STOPPED);assert(!stream(c).available);lie_core_destroy(c);
    execution_fixture_counts n=execution_fixture_snapshot();
    assert(n.models_closed==n.staged_opens && !n.models_live && !n.events_live && !n.calls_live);
    assert(n.allocations==n.releases);
}
static void stop(lie_core *c) {lie_core_stop(c);stopped(c);}
/* Hold publication at the first owner snapshot. This makes the gap between
 * publishing READY and publishing cache statistics directly observable. */
enum snapshot_gate { PASS, ARM, HELD, FAIL };
static atomic_int snapshot_gate;

lie_status __real_lie_core_execution_snapshot(lie_core_execution *,lie_core_execution_info *,lie_error *);
lie_status __wrap_lie_core_execution_snapshot(lie_core_execution *x,lie_core_execution_info *out,lie_error *e) {
    int armed=ARM;
    if(atomic_compare_exchange_strong(&snapshot_gate,&armed,HELD)) {
        for(unsigned n=0;n<5000 && atomic_load(&snapshot_gate)==HELD;++n)pause_short();
        int reply=atomic_exchange(&snapshot_gate,PASS);
        assert(reply==PASS || reply==FAIL);
        if(reply==FAIL) {
            snprintf(e->message,sizeof(e->message),"initial stream snapshot failed");
            return LIE_BACKEND_FAILED;
        }
    }
    return __real_lie_core_execution_snapshot(x,out,e);
}

static void initial_stream_publication(bool fail) {
    execution_fixture_reset(5,EXEC_FIXTURE_OK);
    lie_core_options o=options(2,true);
    atomic_store(&snapshot_gate,ARM);
    lie_core *c=lie_core_create(&o);assert(c);
    for(unsigned n=0;n<5000 && atomic_load(&snapshot_gate)!=HELD;++n)pause_short();
    assert(atomic_load(&snapshot_gate)==HELD);
    assert(info(c).state==LIE_LOADING);
    assert(!stream(c).available);
    atomic_store(&snapshot_gate,fail?FAIL:PASS);
    if(fail) {
        lie_core_info state=wait_state(c,LIE_FAILED);
        assert(!strcmp(state.error,"initial stream snapshot failed"));
        assert(!stream(c).available);
    } else {
        wait_state(c,LIE_READY);
        lie_core_expert_stream_info i=stream(c);
        assert(i.available && i.requested && i.cache_slots==2 && !i.read_bytes);
    }
    stop(c);
}
static void parts_and_windows(unsigned parts) {
    execution_fixture_reset(parts,EXEC_FIXTURE_OK);lie_core_options o=options(2,true);lie_core *c=start(&o);
    lie_core_expert_stream_info i=stream(c);
    assert(i.available && !i.ram_available && i.requested && i.cache_slots==2 && !i.read_bytes);
    assert(!strcmp(i.owner,"core") && !strcmp(i.priority,"ds4-selected-lru-v1"));
    lie_job *j=submit(c,1,8,3);lie_job_info ji=retired(j,LIE_FINISH_LENGTH);
    assert(ji.prefill_tokens==8 && ji.prefill_calls==2 && ji.output_tokens==3 && ji.decode_calls==3);
    assert(ji.prefill_timing_scope==LIE_TIMING_PREPARED_PHASES);
    assert(ji.retired && ji.timing_valid && ji.prefill_ns > 0 && ji.decode_ns > 0);
    i=stream(c);assert(i.read_bytes && i.transfer_bytes && i.completed_loads && i.evictions);
    assert(i.calls_started[0]==2 && i.calls_finished[0]==2 && i.calls_started[1]==3 && i.calls_finished[1]==3);
    assert(i.windows[0]>i.calls_finished[0]*4 && i.regions[0]==i.calls_finished[0]*4);
    execution_fixture_counts n=execution_fixture_snapshot();assert(n.weight_checks && !n.calls_live);
    assert(n.begin[0]==2 && n.begin[1]==3 && n.release==5);
    lie_throughput_info rates;lie_throughput_info_init(&rates);
    assert(lie_core_throughput_snapshot(c,&rates,NULL)==LIE_OK);
    assert(rates.prefill.scope==LIE_TIMING_PREPARED_PHASES && rates.prefill.tokens==8 && rates.prefill.calls==2);
    assert(rates.decode.scope==LIE_TIMING_PREPARED_PHASES && rates.decode.tokens==3);
    lie_job_release(j);stop(c);
}
static void resident_and_seed(void) {
    execution_fixture_reset(5,EXEC_FIXTURE_OK);lie_core_options o=options(6,false);
    assert(lie_expert_stream_option(&o.expert_stream,"--ssd-streaming-full-layers","1",NULL)==LIE_OK);
    assert(lie_expert_stream_option(&o.expert_stream,"--ssd-streaming-preload-experts","2",NULL)==LIE_OK);
    lie_core *c=start(&o);lie_core_expert_stream_info i=stream(c);
    assert(i.pinned_slots==4 && i.cache_slots==6 && i.completed_loads==6 && i.read_bytes);
    lie_job *j=submit(c,1,4,1);retired(j,LIE_FINISH_LENGTH);i=stream(c);
    assert(i.pinned_slots==4 && i.evictions && i.windows[0]>4);
    lie_job_release(j);stop(c);
    execution_fixture_reset(5,EXEC_FIXTURE_OK);o=options(0,false);c=start(&o);
    i=stream(c);assert(i.cache_slots==8 && i.completed_loads==2);stop(c);
}
static void provider_window_limit(void) {
    execution_fixture_reset(3, EXEC_FIXTURE_SMALL_WINDOW);
    lie_core_options o = options(8, true);
    o.prefix_cache_bytes = LIE_CACHE_RAM_AUTO;
    lie_core *c = start(&o);
    lie_job *j = submit(c, 1, 4, 1);
    retired(j, LIE_FINISH_LENGTH);
    lie_core_expert_stream_info i = stream(c);
    assert(i.cache_slots == 8 && i.regions[0] == 4 && i.windows[0] == 8);
    assert(i.calls_finished[0] == 1 && i.calls_finished[1] == 1);
    lie_job_release(j);
    stop(c);
}
static void peer_and_cancel(lie_schedule_mode mode) {
    execution_fixture_reset(5,EXEC_FIXTURE_OK);lie_core_options o=options(8,false);lie_core *c=start(&o);
    assert(lie_core_set_schedule_mode(c,mode,NULL)==LIE_OK);execution_fixture_hold(1,true);
    lie_job *a=submit(c,1,4,1);
    for(unsigned n=0;n<5000 && !execution_fixture_snapshot().waiting[1];++n)pause_short();
    assert(execution_fixture_snapshot().waiting[1]);
    lie_job *b=submit(c,2,4,2);retired(b,LIE_FINISH_LENGTH);
    lie_job_info ai;lie_job_snapshot(a,&ai);assert(!ai.retired && !ai.prefill_calls && !ai.output_tokens);
    assert(fake_calls_snapshot().prefill==1 && fake_calls_snapshot().decode==2 && fake_calls_snapshot().close==1);
    lie_throughput_info rates;lie_throughput_info_init(&rates);assert(lie_core_throughput_snapshot(c,&rates,NULL)==LIE_OK);
    assert(rates.prefill.active==1 && rates.prefill.calls==0); /* Pending overlap cohort not double-counted. */
    lie_job_release(b);
    for(unsigned n=0;n<50;++n)pause_short();
    unsigned progress=execution_fixture_snapshot().progress;
    for(unsigned n=0;n<20;++n)pause_short();
    assert(execution_fixture_snapshot().progress==progress); /* Event-driven, no owner polling spin. */
    lie_job_cancel(a);lie_job_release(a);lie_core_stop(c);
    for(unsigned n=0;n<20;++n)pause_short();
    assert(info(c).state!=LIE_STOPPED && execution_fixture_snapshot().calls_live==1);
    assert(fake_calls_snapshot().close==1); /* Last consumer still owns cancelled input. */
    execution_fixture_hold(1,false);stopped(c);assert(fake_calls_snapshot().close==2);
}
static void decode_cancel(void) {
    execution_fixture_reset(5,EXEC_FIXTURE_OK);lie_core_options o=options(8,false);lie_core *c=start(&o);
    execution_fixture_hold_decode(1,true);lie_job *j=submit(c,1,4,3);
    for(unsigned n=0;n<5000 && !execution_fixture_snapshot().waiting[1];++n)pause_short();
    assert(execution_fixture_snapshot().waiting[1] && info(c).prefill_returned==1 && info(c).decode_started==1);
    lie_job_cancel(j);lie_job_release(j);lie_core_stop(c);
    for(unsigned n=0;n<20;++n)pause_short();
    assert(!fake_calls_snapshot().close && execution_fixture_snapshot().calls_live==1 && info(c).state!=LIE_STOPPED);
    execution_fixture_hold_decode(1,false);stopped(c);
    assert(fake_calls_snapshot().prefill==1 && !fake_calls_snapshot().decode && fake_calls_snapshot().close==1);
}
static void cold_prefill_waits_for_decode_fence(void) {
    execution_fixture_reset(5,EXEC_FIXTURE_OK);
    lie_core_options o=options(8,false);
    lie_core *core=start(&o);
    /* Use the multi-slot library default without an explicit mode override. */
    assert(lie_core_trace_enable(core,true,NULL)==LIE_OK);
    execution_fixture_hold_decode(1,true);
    execution_fixture_hold(2,true);
    lie_job *decoding=submit(core,1,4,3);
    for(unsigned n=0;n<5000 && !execution_fixture_snapshot().waiting[1];++n)
        pause_short();
    assert(execution_fixture_snapshot().waiting[1]);
    lie_job *cold=submit(core,2,12,1);
    for(unsigned n=0;n<20;++n)pause_short();
    assert(execution_fixture_snapshot().begin[0]==1 &&
           execution_fixture_snapshot().begin[1]==1);
    execution_fixture_hold_decode(1,false);
    for(unsigned n=0;n<5000 && !execution_fixture_snapshot().waiting[2];++n)
        pause_short();
    assert(execution_fixture_snapshot().waiting[2]);
    for(unsigned n=0;n<20;++n)pause_short();
    assert(execution_fixture_snapshot().begin[1]==1);
    execution_fixture_hold(2,false);
    retired(decoding,LIE_FINISH_LENGTH);
    retired(cold,LIE_FINISH_LENGTH);

    lie_schedule_event event;lie_schedule_event_init(&event);
    uint64_t owner=0;
    unsigned exclusive_intervals=0,decode_intervals=0;
    bool decode_pending=false;
    while(lie_core_trace_next(core,&event)==1){
        if(event.kind==LIE_TRACE_DECODE_BEGIN){
            assert(!owner&&!decode_pending);decode_pending=true;
        }else if(event.kind==LIE_TRACE_DECODE_END){
            assert(!owner&&decode_pending);decode_pending=false;++decode_intervals;
        }else if(event.kind==LIE_TRACE_COLD_PREFILL_ACQUIRED){
            assert(!owner&&!decode_pending);
            assert((exclusive_intervals==0&&decode_intervals==0)||
                   (exclusive_intervals==1&&decode_intervals==1));
            owner=event.jobs[0];
        }else if(event.kind==LIE_TRACE_COLD_PREFILL_RELEASED){
            assert(owner&&owner==event.jobs[0]&&event.status==LIE_OK);
            assert(event.positions[0]==(exclusive_intervals==0?4u:12u));
            owner=0;++exclusive_intervals;
        }
    }
    lie_schedule_info schedule;lie_schedule_info_init(&schedule);
    assert(lie_core_schedule_snapshot(core,&schedule,NULL)==LIE_OK);
    assert(exclusive_intervals==2&&decode_intervals>=2&&!decode_pending&&
           !owner&&!schedule.trace_dropped);
    lie_job_release(decoding);lie_job_release(cold);stop(core);
}

/* A restored prefix avoids the cold decode pause. Its remaining chunks still
 * form one prompt, even if an asynchronous region waits for a device fence. */
static void eight_slots_serialize_reused_suffix(unsigned restored_mask,unsigned first_output,
                                               unsigned peer_output) {
    enum { USERS=LIE_SCHEDULER_ROWS };
    execution_fixture_reset(5,EXEC_FIXTURE_OK);
    lie_core_options o=options(8,false);
    o.max_active=USERS;
    o.live_session_cache=false;
    o.prefix_cache_bytes=1u<<20;
    o.cache_policy.enabled=false;
    lie_core *core=start(&o);
    for(unsigned i=0;i<USERS;++i)if(restored_mask & (1u<<i)){
        lie_job *seed=submit(core,(int32_t)i+1,4,1);
        retired(seed,LIE_FINISH_LENGTH);
        lie_job_release(seed);
    }
    assert(lie_core_trace_enable(core,true,NULL)==LIE_OK);
    execution_fixture_hold(1,true);
    lie_job *jobs[USERS]={submit(core,1,restored_mask & 1u ? 16 : 12,first_output)};
    for(unsigned n=0;n<5000 && !execution_fixture_snapshot().waiting[1];++n)
        pause_short();
    assert(execution_fixture_snapshot().waiting[1]);
    for(unsigned i=1;i<USERS;++i)
        jobs[i]=submit(core,(int32_t)i+1,restored_mask & (1u<<i) ? 16 : 12,peer_output);
    uint64_t ids[USERS]={0},active=0,cold=0,serial=0;
    bool chunk_pending=false;
    unsigned decoding=0;
    unsigned decoded[USERS]={0};
    unsigned admitted=0,grants=0,chunks=0,reused=0,completed=0;
    lie_schedule_event e;lie_schedule_event_init(&e);
    /* Take the admission records out of the ring before releasing the
     * fence. Eight restores, captures and single-row decode batches can
     * otherwise exceed the ring even when all calls finish correctly. */
    bool released=false;
    for(;;){
        int next=lie_core_trace_next(core,&e);
        assert(next>=0);
        if(!next){
            if(released)break;
            released=true;
            execution_fixture_hold(1,false);
            for(unsigned i=0;i<USERS;++i){
                lie_job_info j=retired(jobs[i],LIE_FINISH_LENGTH);
                assert(j.cached_tokens==(restored_mask & (1u<<i) ? 4u : 0u));
                assert(j.prefill_tokens==12 && j.output_tokens==(i ? peer_output : first_output));
                lie_job_release(jobs[i]);
            }
            continue;
        }
        ++serial;
        assert(e.serial==serial && e.status==LIE_OK);
        if(e.kind==LIE_TRACE_ADMITTED){
            assert(admitted<USERS && e.jobs[0]);
            ids[admitted++]=e.jobs[0];
            continue;
        }
        unsigned i=0;
        while(i<admitted && ids[i]!=e.jobs[0])++i;
        assert(i<admitted);
        unsigned bit=1u<<i;
        if(e.kind==LIE_TRACE_PREFILL_REUSED){
            /* Peer restores may finish while another suffix holds its turn. */
            assert((restored_mask & bit) && !(reused & bit) && e.tokens[0]==4);
            reused|=bit;
        }else if(e.kind==LIE_TRACE_COLD_PREFILL_ACQUIRED){
            assert(!active && !cold && !decoding);
            assert(!(restored_mask & bit) && !(grants & bit));
            /* With no pending restore, every earlier miss is eligible first. */
            assert(((bit-1u) & ~restored_mask & ~completed)==0);
            cold=e.jobs[0];grants|=bit;
        }else if(e.kind==LIE_TRACE_COLD_PREFILL_RELEASED){
            assert(!active && cold==e.jobs[0] && (completed & bit));
            cold=0;
        }else if(e.kind==LIE_TRACE_PREFILL_BEGIN){
            assert(!chunk_pending && e.rows==1);
            chunk_pending=true;
            if(!active)active=e.jobs[0];
            assert(active==e.jobs[0] && !(completed & bit));
            assert(cold ? cold==active : (reused & bit)!=0);
            assert(e.positions[0]==4*chunks+(cold ? 0u : 4u) && e.tokens[0]==4);
        }else if(e.kind==LIE_TRACE_PREFILL_END){
            assert(chunk_pending && e.rows==1 && active && active==e.jobs[0]);
            assert(e.positions[0]==4*(chunks+1)+(cold ? 0u : 4u) && e.tokens[0]==4);
            chunk_pending=false;
            if(++chunks==3){active=0;chunks=0;completed|=bit;}
        }else if(e.kind==LIE_TRACE_DECODE_BEGIN || e.kind==LIE_TRACE_DECODE_END){
            assert(!cold && e.rows>0 && e.rows<=USERS);
            unsigned members=0;
            for(unsigned r=0;r<e.rows;++r){
                unsigned u=0;
                while(u<admitted && ids[u]!=e.jobs[r])++u;
                assert(u<admitted && !(members & (1u<<u)));
                members|=1u<<u;
                if(e.kind==LIE_TRACE_DECODE_END)decoded[u]+=e.tokens[r];
            }
            assert(!(members & ~completed));
            if(e.kind==LIE_TRACE_DECODE_BEGIN){
                assert(!decoding);
                decoding=members;
            }else{
                assert(decoding==members);
                decoding=0;
            }
        }
    }
    lie_schedule_info schedule;lie_schedule_info_init(&schedule);
    assert(lie_core_schedule_snapshot(core,&schedule,NULL)==LIE_OK && !schedule.trace_dropped);
    assert(schedule.trace_records==serial && !schedule.trace_pending);
    assert(!chunk_pending && !decoding);
    for(unsigned i=0;i<USERS;++i)assert(decoded[i]==(i ? peer_output : first_output));
    assert(!active && !cold && admitted==USERS && completed==(1u<<USERS)-1);
    assert(reused==restored_mask && grants==(completed & ~reused));
    stop(core);
}

static void reused_turn_allows_full_hit_and_drains_on_cancel(void) {
    execution_fixture_reset(5,EXEC_FIXTURE_OK);
    lie_core_options o=options(8,false);
    o.max_active=LIE_SCHEDULER_ROWS;
    o.live_session_cache=false;
    o.prefix_cache_bytes=1u<<20;
    o.cache_policy.enabled=false;
    lie_core *core=start(&o);
    for(int32_t tag=1;tag<=3;++tag){
        lie_job *seed=submit(core,tag,4,1);
        retired(seed,LIE_FINISH_LENGTH);
        lie_job_release(seed);
    }
    execution_fixture_hold(1,true);
    lie_job *first=submit(core,1,16,1);
    for(unsigned n=0;n<5000 && !execution_fixture_snapshot().waiting[1];++n)
        pause_short();
    assert(execution_fixture_snapshot().waiting[1]);
    unsigned started=execution_fixture_snapshot().begin[LIE_REGION_PREFILL];
    lie_job *next=submit(core,3,16,1);
    lie_job *hit=submit(core,2,4,1);
    lie_job_info full=retired(hit,LIE_FINISH_LENGTH);
    assert(full.cached_tokens==4 && !full.prefill_calls && full.output_tokens==1);
    assert(execution_fixture_snapshot().begin[LIE_REGION_PREFILL]==started);
    lie_job_cancel(first);
    for(unsigned n=0;n<5000 && !execution_fixture_snapshot().cancel;++n)
        pause_short();
    execution_fixture_counts pending=execution_fixture_snapshot();
    assert(pending.cancel==1 && pending.calls_live==1 && pending.begin[LIE_REGION_PREFILL]==started);
    execution_fixture_hold(1,false);
    retired(first,LIE_FINISH_CANCEL);
    lie_job_info suffix=retired(next,LIE_FINISH_LENGTH);
    assert(suffix.cached_tokens==4 && suffix.prefill_tokens==12 && suffix.output_tokens==1);
    lie_job_release(first);lie_job_release(next);lie_job_release(hit);
    stop(core);
}

static void cancelled_cold_prefill_waits_for_region_retirement(void) {
    execution_fixture_reset(5,EXEC_FIXTURE_OK);
    lie_core_options o=options(8,false);
    o.max_active=3;
    o.live_session_cache=false;
    lie_core *core=start(&o);
    assert(lie_core_set_schedule_mode(core,LIE_SCHEDULE_COLD_EXCLUSIVE,NULL)==LIE_OK);
    int32_t peer_tokens[]={0,1,3,4};
    lie_core_request peer_request;lie_core_request_init(&peer_request);
    peer_request.kind=LIE_INPUT_TOKENS;peer_request.tokens=peer_tokens;peer_request.token_count=4;
    peer_request.max_tokens=64;peer_request.eos_policy=LIE_EOS_IGNORE;
    lie_job *peer=NULL;
    assert(lie_core_submit(core,&peer_request,&peer)==0);
    for(unsigned n=0;n<5000 && !info(core).output_blocked;++n)pause_short();
    assert(info(core).output_blocked==1);
    lie_job_info blocked;
    lie_job_snapshot(peer,&blocked);
    assert(!blocked.retired && blocked.output_tokens+2u<64u);
    assert(lie_core_trace_enable(core,true,NULL)==LIE_OK);

    execution_fixture_hold(2,true);
    lie_job *cold=submit(core,2,8,1);
    for(unsigned n=0;n<5000 && !execution_fixture_snapshot().waiting[2];++n)pause_short();
    execution_fixture_counts pending=execution_fixture_snapshot();
    assert(pending.waiting[2] && pending.calls_live==1 && pending.begin[LIE_REGION_PREFILL]==2);
    lie_job *next=submit(core,3,8,1);
    lie_flow_event output;
    assert(lie_flow_next(lie_job_flow(peer),&output)==LIE_FLOW_OK);
    assert(output.end==LIE_FLOW_ACTIVE);
    assert(lie_flow_release(lie_job_flow(peer),output.ticket)==LIE_FLOW_OK);
    assert(lie_flow_request(lie_job_flow(peer),1)==LIE_FLOW_OK);
    lie_job_cancel(cold);
    for(unsigned n=0;n<5000 && !execution_fixture_snapshot().cancel;++n)pause_short();
    execution_fixture_counts cancelling=execution_fixture_snapshot();
    lie_job_info stalled;
    lie_job_snapshot(cold,&stalled);
    assert(cancelling.cancel==1 && cancelling.calls_live==1 && !stalled.retired);
    assert(cancelling.begin[LIE_REGION_PREFILL]==pending.begin[LIE_REGION_PREFILL]);
    assert(cancelling.begin[LIE_REGION_DECODE]==pending.begin[LIE_REGION_DECODE]);

    execution_fixture_hold(2,false);
    lie_job_info cancelled=retired(cold,LIE_FINISH_CANCEL);
    lie_job_info continued=retired(next,LIE_FINISH_LENGTH);
    assert(!cancelled.prefill_tokens&&!cancelled.output_tokens);
    assert(continued.prefill_tokens==8&&continued.prefill_calls==2&&continued.output_tokens==1);
    lie_schedule_event event;lie_schedule_event_init(&event);
    uint64_t owner=0;
    unsigned acquired=0,released=0;
    bool peer_resumed=false;
    while(lie_core_trace_next(core,&event)==1){
        if(event.kind==LIE_TRACE_COLD_PREFILL_ACQUIRED){
            assert(!owner && acquired==released && acquired<2);
            assert(!acquired || peer_resumed);
            owner=event.jobs[0];++acquired;
        }else if(event.kind==LIE_TRACE_PREFILL_BEGIN){
            assert(owner&&owner==event.jobs[0]);
        }else if(event.kind==LIE_TRACE_COLD_PREFILL_RELEASED){
            assert(owner&&owner==event.jobs[0]);
            assert(event.status==(released?LIE_OK:LIE_CANCELLED));
            owner=0;++released;
        }else if(event.kind==LIE_TRACE_DECODE_BEGIN){
            assert(!owner&&released>0);
            if(released==1){assert(event.rows==1);peer_resumed=true;}
        }
    }
    lie_schedule_info schedule;lie_schedule_info_init(&schedule);
    assert(lie_core_schedule_snapshot(core,&schedule,NULL)==LIE_OK);
    assert(acquired==2&&released==2&&peer_resumed&&!owner&&!schedule.trace_dropped);
    assert(info(core).state==LIE_READY);
    lie_job_cancel(peer);retired(peer,LIE_FINISH_CANCEL);
    lie_job_release(peer);lie_job_release(cold);lie_job_release(next);stop(core);
}

static void copy_wait_and_peer(void) {
    execution_fixture_reset(5,EXEC_FIXTURE_OK);lie_core_options o=options(8,false);lie_core *c=start(&o);
    /* This control intentionally advances a second prompt during a copy wait. */
    assert(lie_core_set_schedule_mode(c,LIE_SCHEDULE_FAIR,NULL)==LIE_OK);
    execution_fixture_hold_copies(true);lie_job *a=submit(c,1,4,1);
    for(unsigned n=0;n<5000 && execution_fixture_snapshot().events_live<2;++n)pause_short();
    assert(execution_fixture_snapshot().events_live>=2 && !fake_calls_snapshot().prefill);
    lie_job *b=submit(c,2,4,1);retired(b,LIE_FINISH_LENGTH);
    lie_job_info ai;lie_job_snapshot(a,&ai);assert(!ai.prefill_calls && !ai.retired);
    lie_job_release(b);lie_job_cancel(a);retired(a,LIE_FINISH_CANCEL);lie_job_release(a);
    /* A cancelled unborrowed request can detach its input while independent
     * core transfer buffers remain owned. Checked shutdown fences them before
     * closing their source parent; no consumer is fabricated for unused data. */
    stop(c);assert(execution_fixture_snapshot().drain);
}
static void file_wait_and_parent(void) {
    execution_fixture_reset(5,EXEC_FIXTURE_OK);lie_core_options o=options(8,false);lie_core *c=start(&o);
    assert(lie_core_set_schedule_mode(c,LIE_SCHEDULE_FAIR,NULL)==LIE_OK);
    execution_fixture_hold_reads(true);lie_job *a=submit(c,1,4,1);
    for(unsigned n=0;n<5000 && !execution_fixture_snapshot().reads_waiting;++n)pause_short();
    assert(execution_fixture_snapshot().reads_waiting==1); /* Exactly the one existing I/O worker. */
    lie_job *b=submit(c,2,4,1);retired(b,LIE_FINISH_LENGTH);lie_job_release(b);
    lie_job_cancel(a);retired(a,LIE_FINISH_CANCEL);lie_job_release(a);lie_core_stop(c);
    for(unsigned n=0;n<20;++n)pause_short();
    execution_fixture_counts n=execution_fixture_snapshot();
    assert(!n.calls_live && n.reads_waiting==1 && n.models_live==1 && !n.models_closed && info(c).state!=LIE_STOPPED);
    execution_fixture_hold_reads(false);stopped(c);
}
static void separate_core_clients(void) {
    execution_fixture_reset(3,EXEC_FIXTURE_OK);lie_core_options o=options(2,true);
    lie_core *a=start(&o),*b=start(&o);
    lie_job *aj=submit(a,1,4,2),*bj=submit(b,2,4,2);
    retired(aj,LIE_FINISH_LENGTH);retired(bj,LIE_FINISH_LENGTH);
    lie_job_release(aj);lie_job_release(bj);lie_core_stop(a);lie_core_stop(b);
    wait_state(a,LIE_STOPPED);wait_state(b,LIE_STOPPED);stopped(a);stopped(b);
}
static void failures(void) {
    unsigned faults[]={EXEC_FIXTURE_BAD_BUDGET,EXEC_FIXTURE_BAD_READY_FD};
    for(unsigned k=0;k<sizeof(faults)/sizeof(*faults);++k) {
        execution_fixture_reset(5,faults[k]);lie_core_options o=options(2,true);
        lie_core *c=lie_core_create(&o);assert(c);wait_state(c,LIE_FAILED);
        execution_fixture_counts n=execution_fixture_snapshot();assert(!n.allocations && !n.admit && !n.begin[0]);
        assert(!stream(c).available);stop(c);
    }
    for(unsigned fault=EXEC_FIXTURE_BAD_KEY;fault<=EXEC_FIXTURE_BAD_FRONTIER;++fault) {
        execution_fixture_reset(5,fault);lie_core_options o=options(2,true);lie_core *c=start(&o);
        lie_job *j=submit(c,1,4,1);retired(j,LIE_FINISH_BACKEND);wait_state(c,LIE_FAILED);
        assert(!stream(c).available && !fake_calls_snapshot().decode);
        execution_fixture_counts n=execution_fixture_snapshot();assert(n.begin[0]==1 && n.release==1);
        assert(!n.calls_live && !n.events_live && n.drain);lie_job_release(j);stop(c);
    }
}
int main(void) {
    initial_stream_publication(false);initial_stream_publication(true);
    unsigned parts[]={1,2,3,5,16};
    for(unsigned i=0;i<sizeof(parts)/sizeof(*parts);++i)parts_and_windows(parts[i]);
    resident_and_seed();provider_window_limit();peer_and_cancel(LIE_SCHEDULE_FAIR);peer_and_cancel(LIE_SCHEDULE_SWEEP);
    decode_cancel();cold_prefill_waits_for_decode_fence();
    eight_slots_serialize_reused_suffix(0x01,1,1);
    eight_slots_serialize_reused_suffix(0x55,1,1);
    eight_slots_serialize_reused_suffix(0xff,1,1);
    /* Hold the first cold dispatch while seven more users arrive. Keep
     * that row generating during later admissions. Twelve output tokens
     * bound the region provider to 24 decode events in the 128-event ring. */
    eight_slots_serialize_reused_suffix(0x00,5,1);
    eight_slots_serialize_reused_suffix(0xaa,5,1);
    /* Every row keeps generating after its first token. Test three chunks
     * per prompt with cold, mixed and entirely restored prefixes. */
    eight_slots_serialize_reused_suffix(0x00,2,2);
    eight_slots_serialize_reused_suffix(0x55,2,2);
    eight_slots_serialize_reused_suffix(0xff,2,2);
    reused_turn_allows_full_hit_and_drains_on_cancel();
    cancelled_cold_prefill_waits_for_region_retirement();copy_wait_and_peer();
    file_wait_and_parent();separate_core_clients();failures();
    puts("PASS: shared C17 core regions/windows, actual private file I/O, peer readiness, cancellation and fences (NOT-INFERENCE)");
    return 0;
}
