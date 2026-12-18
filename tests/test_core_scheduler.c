/* SPDX-License-Identifier: MIT */
/* Real core + synthetic provider; no model/GPU execution. NOT-INFERENCE. */
#include "lie/core.h"
#include "fake_executor.h"
#include "../src/diagnostics.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
/* Only one fixture core at a time. Read the counters after its worker stops. */
static lie_sequence *isolated_sequence;
static unsigned isolated_calls, prefill_before, isolated_at[3*LIE_SCHEDULER_ROWS];
void lie_sequence_isolated_prefill(lie_sequence *sequence, bool active) {
    assert(sequence);
    if(active) {
        assert(!isolated_sequence);
        isolated_sequence=sequence;
        prefill_before=fake_calls_snapshot().prefill;
        if(isolated_calls<3*LIE_SCHEDULER_ROWS) isolated_at[isolated_calls]=prefill_before;
        ++isolated_calls;
    } else {
        assert(isolated_sequence==sequence);
        assert(fake_calls_snapshot().prefill==prefill_before+1);
        isolated_sequence=NULL;
    }
}
static void pause_short(void){struct timespec t={0,1000000};nanosleep(&t,NULL);}
static lie_schedule_info view(lie_core *c){
    lie_schedule_info out;lie_schedule_info_init(&out);
    assert(lie_core_schedule_snapshot(c,&out,NULL)==LIE_OK);return out;
}
static lie_core *start_default(unsigned width, size_t cache_bytes){
    fake_calls_reset();lie_core_options o;lie_core_options_init(&o);
    o.model_path=":fixture:";o.context=1024;o.chunk=2;
    o.max_active=width;o.prefix_cache_bytes=cache_bytes;
    o.live_session_cache=false;
    o.cache_policy.enabled=false;
    lie_core *c=lie_core_create(&o);assert(c);
    lie_schedule_info initial=view(c);
    assert(initial.revision==1);
    assert(initial.mode==(width==1 ? LIE_SCHEDULE_FAIR : LIE_SCHEDULE_COLD_EXCLUSIVE));
    for(unsigned k=0;k<5000;++k){lie_core_info i;lie_core_snapshot(c,&i);
        if(i.state==LIE_READY)return c;
        pause_short();}
    assert(!"ready deadline");return NULL;
}
static lie_core *start_with(lie_schedule_mode mode, unsigned width, size_t cache_bytes){
    lie_core *c=start_default(width,cache_bytes);
    assert(lie_core_set_schedule_mode(c,mode,NULL)==LIE_OK);
    return c;
}
static lie_core *start(lie_schedule_mode mode){
    return start_with(mode,3,0);
}
static lie_job *submit_mode(lie_core *c,size_t count,unsigned output,int32_t mode){
    int32_t tokens[32];assert(count&&count<=32);for(size_t i=0;i<count;++i)tokens[i]=1;
    tokens[0]=mode;
    lie_core_request r;lie_core_request_init(&r);r.kind=LIE_INPUT_TOKENS;
    r.tokens=tokens;r.token_count=count;r.max_tokens=output;
    lie_job *j=NULL;assert(!lie_core_submit(c,&r,&j));return j;
}
static lie_job *submit(lie_core *c,size_t count,unsigned output){return submit_mode(c,count,output,1);}
static void stop(lie_core *c){
    lie_core_stop(c);
    bool stopped=false;
    for(unsigned k=0;k<5000;++k){lie_core_info info;lie_core_snapshot(c,&info);
        if(info.state==LIE_STOPPED){stopped=true;break;}
        pause_short();}
    assert(stopped);
    assert(lie_core_set_schedule_mode(c,LIE_SCHEDULE_SWEEP,NULL)==LIE_CANCELLED);
    lie_core_destroy(c);
}
static void finish(lie_core *c,lie_job *a,lie_job *b,lie_job *d){
    bool ended[3]={false,false,false};lie_job *jobs[]={a,b,d};
    for(unsigned k=0;k<5000&&(!ended[0]||!ended[1]||!ended[2]);++k){
        for(unsigned i=0;i<3;++i)if(!ended[i]){
            lie_flow_event e;lie_flow_status rc=lie_flow_next(lie_job_flow(jobs[i]),&e);
            if(rc==LIE_FLOW_WOULD_BLOCK)continue;
            assert(rc==LIE_FLOW_OK);
            if(e.end==LIE_FLOW_ACTIVE){assert(lie_flow_release(lie_job_flow(jobs[i]),e.ticket)==LIE_FLOW_OK);
                lie_flow_status added=lie_flow_request(lie_job_flow(jobs[i]),e.tokens);assert(added==LIE_FLOW_OK||added==LIE_FLOW_CLOSED);}
            else {assert(e.end==LIE_FLOW_COMPLETE);ended[i]=true;}
        }
        pause_short();
    }
    assert(ended[0]&&ended[1]&&ended[2]);lie_job_release(a);lie_job_release(b);lie_job_release(d);
    stop(c);
}
static void order(lie_schedule_mode mode){
    lie_core *c=start(mode);assert(lie_core_trace_enable(c,true,NULL)==LIE_OK);
    fake_barrier_arm_phase(FAKE_PREFILL);lie_job *a=submit(c,4,8);fake_barrier_wait();
    lie_job *b=submit(c,16,2),*d=submit(c,16,2);fake_barrier_release();
    for(unsigned k=0;k<5000;++k){lie_job_info bi,di;lie_job_snapshot(b,&bi);lie_job_snapshot(d,&di);if(bi.retired&&di.retired)break;pause_short();}
    lie_job_info bi;lie_job_snapshot(b,&bi);assert(bi.retired&&bi.prefill_tokens==16);
    lie_schedule_info info=view(c);assert(info.trace_enabled&&info.counters_exact&&!info.trace_dropped);
    uint64_t id_a=0,id_b=0;unsigned b_completed=0,prefills=0;bool saw_first_a=false,a_retired=false;
    lie_trace_kind pending_end=LIE_TRACE_ADMITTED;
    lie_schedule_event e;lie_schedule_event_init(&e);
    while(lie_core_trace_next(c,&e)==1){
        assert(e.clock_valid);
        /* A peer can become ready while a device phase owns the worker. */
        if(e.kind==LIE_TRACE_PREFILL_BEGIN || e.kind==LIE_TRACE_DECODE_BEGIN){
            assert(pending_end==LIE_TRACE_ADMITTED);
            pending_end=e.kind==LIE_TRACE_PREFILL_BEGIN ? LIE_TRACE_PREFILL_END : LIE_TRACE_DECODE_END;
        }else if(e.kind==LIE_TRACE_PREFILL_END || e.kind==LIE_TRACE_DECODE_END){
            assert(e.kind==pending_end);
            pending_end=LIE_TRACE_ADMITTED;
        }
        if(e.kind==LIE_TRACE_ADMITTED){if(!id_a)id_a=e.jobs[0];else if(!id_b)id_b=e.jobs[0];}
        if(e.kind==LIE_TRACE_PREFILL_END&&e.jobs[0]==id_b)b_completed=e.positions[0];
        if(e.kind==LIE_TRACE_RETIRED&&e.jobs[0]==id_a)a_retired=true;
        if(saw_first_a&&e.kind==LIE_TRACE_PREFILL_END)++prefills;
        if(saw_first_a&&e.kind==LIE_TRACE_DECODE_BEGIN){
            if(mode==LIE_SCHEDULE_FAIR&&!a_retired)assert(prefills<=1);
            prefills=0;
        }
        if(e.kind==LIE_TRACE_DECODE_BEGIN&&!saw_first_a){
            for(unsigned i=0;i<e.rows;++i)if(e.jobs[i]==id_a){
                saw_first_a=true;
                if(mode==LIE_SCHEDULE_FAIR)assert(b_completed==2);
                else assert(b_completed==4);
            }
        }
    }
    assert(id_a&&id_b&&id_a!=id_b&&saw_first_a&&b_completed==16);
    lie_schedule_info bad=info;bad.abi_version++;lie_schedule_info saved=bad;
    assert(lie_core_schedule_snapshot(c,&bad,NULL)==LIE_INVALID&&!memcmp(&bad,&saved,sizeof(bad)));
    assert(lie_core_set_schedule_mode(c,(lie_schedule_mode)9,NULL)==LIE_INVALID);
    uint64_t revision=info.revision;
    assert(lie_core_set_schedule_mode(c,mode,NULL)==LIE_OK&&view(c).revision==revision);
    assert(lie_core_trace_enable(c,false,NULL)==LIE_OK);
    finish(c,a,b,d);
}
static void retired(lie_job *j){
    for(unsigned k=0;k<5000;++k){lie_job_info info;lie_job_snapshot(j,&info);
        if(info.retired)return;
        pause_short();}
    assert(!"retirement deadline");
}
static void cancel_trace(fake_phase phase){
    lie_core *c=start(LIE_SCHEDULE_FAIR);assert(lie_core_trace_enable(c,true,NULL)==LIE_OK);
    fake_barrier_arm_phase(phase);lie_job *j=submit(c,2,16);fake_barrier_wait();
    uint64_t revision=view(c).revision;
    assert(lie_core_set_schedule_mode(c,LIE_SCHEDULE_SWEEP,NULL)==LIE_OK);
    assert(view(c).revision==revision+1);
    lie_job_cancel(j);fake_barrier_release();retired(j);
    lie_job_info info;lie_job_snapshot(j,&info);
    assert(info.finish==LIE_FINISH_CANCEL&&!info.output_tokens);
    uint64_t id=0;bool ended=false;lie_schedule_event e;lie_schedule_event_init(&e);
    while(lie_core_trace_next(c,&e)==1){
        assert(e.rows==1);
        if(e.kind==LIE_TRACE_ADMITTED)id=e.jobs[0];
        assert(id&&e.jobs[0]==id);
        if(e.kind==(phase==FAKE_PREFILL?LIE_TRACE_PREFILL_END:LIE_TRACE_DECODE_END)){
            assert(e.status==(phase==FAKE_PREFILL?LIE_CANCELLED:LIE_OK));
            assert(e.outcomes[0]==LIE_CANCELLED&&!e.tokens[0]);
            assert(e.positions[0]==(phase==FAKE_PREFILL?0u:2u));ended=true;
        }
    }
    assert(ended&&!view(c).trace_dropped);lie_job_release(j);stop(c);
}
static void invalid_frontier_trace(void){
    lie_core *c=start(LIE_SCHEDULE_FAIR);assert(lie_core_trace_enable(c,true,NULL)==LIE_OK);
    lie_job *j=submit_mode(c,2,1,20); /* Synthetic malformed position. */
    retired(j);lie_job_info info;lie_job_snapshot(j,&info);
    assert(info.finish==LIE_FINISH_BACKEND&&!info.output_tokens);
    bool ended=false;lie_schedule_event e;lie_schedule_event_init(&e);
    while(lie_core_trace_next(c,&e)==1)if(e.kind==LIE_TRACE_DECODE_END){
        assert(e.status==LIE_BACKEND_FAILED&&e.outcomes[0]==LIE_BACKEND_FAILED);
        assert(e.positions[0]==2&&!e.tokens[0]);ended=true;
    }
    assert(ended&&view(c).decode_dispatches==1);lie_job_release(j);stop(c);
}
static void batch_trace(void){
    lie_core *c=start(LIE_SCHEDULE_FAIR);assert(lie_core_trace_enable(c,true,NULL)==LIE_OK);
    lie_diagnostics_info diagnostics;lie_diagnostics_info_init(&diagnostics);
    assert(lie_core_diagnostics_snapshot(c,&diagnostics,NULL)==LIE_OK&&!diagnostics.enabled&&!diagnostics.decode.calls);
    assert(lie_core_diagnostics_enable(c,true,NULL)==LIE_OK);
    fake_barrier_arm_phase(FAKE_PREFILL);lie_job *a=submit(c,2,16);fake_barrier_wait();
    lie_job *b=submit(c,2,16);fake_barrier_release();
    assert(lie_core_diagnostics_enable(c,false,NULL)==LIE_RESOURCE_LIMIT);
    for(unsigned k=0;k<5000;++k){lie_core_info info;lie_core_snapshot(c,&info);
        if(info.output_blocked==2)break;
        pause_short();}
    lie_core_info info;lie_core_snapshot(c,&info);assert(info.output_blocked==2);
    unsigned expected=fake_calls_snapshot().batch,observed=0,decode_calls=0;
    uint64_t decode_tokens=0,decode_ns=0;
    uint64_t begin_a=0,begin_b=0;bool began=false;
    lie_schedule_event e;lie_schedule_event_init(&e);
    while(lie_core_trace_next(c,&e)==1){
        if(e.kind==LIE_TRACE_DECODE_END){
            assert(e.clock_valid&&e.status==LIE_OK);++decode_calls;decode_ns+=e.duration_ns;
            for(unsigned i=0;i<e.rows;++i)decode_tokens+=e.tokens[i];
        }
        if(e.kind==LIE_TRACE_DECODE_BEGIN&&e.rows==2){
            assert(!began&&e.jobs[0]!=e.jobs[1]);began=true;
            begin_a=e.jobs[0];begin_b=e.jobs[1];
        }
        if(e.kind==LIE_TRACE_DECODE_END&&e.rows==2){
            assert(began&&e.jobs[0]==begin_a&&e.jobs[1]==begin_b);began=false;++observed;
            for(unsigned i=0;i<2;++i)assert(e.outcomes[i]==LIE_OK&&e.tokens[i]==1&&e.positions[i]>=3);
        }
    }
    assert(observed&&observed==expected&&!began&&!view(c).trace_dropped);
    lie_throughput_info throughput;lie_throughput_info_init(&throughput);
    assert(lie_core_throughput_snapshot(c,&throughput,NULL)==LIE_OK);
    assert(throughput.decode.valid&&throughput.decode.calls==decode_calls);
    assert(throughput.decode.tokens==decode_tokens&&decode_tokens==16&&throughput.decode.duration_ns==decode_ns);
    assert(lie_core_diagnostics_snapshot(c,&diagnostics,NULL)==LIE_OK&&diagnostics.enabled&&diagnostics.valid);
    assert(diagnostics.decode.tokens==decode_tokens&&diagnostics.decode.duration_ns==decode_ns);
    assert(diagnostics.prefill.tokens==throughput.prefill.tokens&&diagnostics.prefill.duration_ns==throughput.prefill.duration_ns);
    assert(diagnostics.prefill_sizes[0].tokens==4&&diagnostics.decode_gaps>=12);
    assert(diagnostics.owner_ns>=diagnostics.owner_other_ns&&diagnostics.owner_other_ns>0);
    assert(diagnostics.host_cpu_valid&&diagnostics.owner_cpu_turns>0&&diagnostics.owner_cpu_ns>0);
    assert(diagnostics.owner_snapshot_cpu_ns<=diagnostics.owner_cpu_ns);
    assert(diagnostics.owner_prepare_cpu_ns<=diagnostics.owner_cpu_ns);
    assert(diagnostics.owner_steering_cpu_ns<=diagnostics.owner_cpu_ns);
    assert(diagnostics.owner_slot_scan_cpu_ns<=diagnostics.owner_cpu_ns);
    assert(diagnostics.owner_store_cpu_ns<=diagnostics.owner_cpu_ns);
    lie_job_info ai,bi;lie_job_snapshot(a,&ai);lie_job_snapshot(b,&bi);
    assert(ai.decode_ns+bi.decode_ns>decode_ns); /* Shared batch time counted once. */
    lie_job_cancel(a);lie_job_cancel(b);retired(a);retired(b);
    assert(lie_core_diagnostics_snapshot(c,&diagnostics,NULL)==LIE_OK&&diagnostics.valid);
    assert(diagnostics.blocked_intervals==2&&diagnostics.blocked_ns>0);
    lie_diagnostics_info bad=diagnostics;bad.abi_version++;
    lie_diagnostics_info saved=bad;
    assert(lie_core_diagnostics_snapshot(c,&bad,NULL)==LIE_INVALID&&!memcmp(&bad,&saved,sizeof(bad)));
    lie_job_release(a);lie_job_release(b);stop(c);
}

static void release_output(lie_job *job){
    lie_flow_event event;
    while(lie_flow_next(lie_job_flow(job),&event)==LIE_FLOW_OK){
        assert(event.end==LIE_FLOW_ACTIVE);
        assert(lie_flow_release(lie_job_flow(job),event.ticket)==LIE_FLOW_OK);
    }
}

static void wait_for_blocked(lie_core *core,unsigned peers){
    unsigned blocked=0;
    for(unsigned i=0;i<5000 && blocked<peers;++i){
        lie_core_info info;lie_core_snapshot(core,&info);
        blocked=info.output_blocked;
        if(blocked<peers)pause_short();
    }
    assert(blocked==peers);
}

static void six_plus_two(lie_schedule_mode mode){
    /* Hold A's first chunk until B is admitted and the peers have enough
     * credits for all seven FAIR boundaries plus a full-width dispatch. */
    lie_core *core=start_with(mode,8,0);
    lie_job *jobs[8];
    for(unsigned i=0;i<6;++i)jobs[i]=submit(core,2,64);
    wait_for_blocked(core,6);
    assert(lie_core_trace_enable(core,true,NULL)==LIE_OK);
    fake_barrier_arm_phase(FAKE_PREFILL);
    jobs[6]=submit_mode(core,8,64,1);
    fake_barrier_wait();
    jobs[7]=submit_mode(core,8,64,3);
    for(unsigned i=0;i<6;++i){
        release_output(jobs[i]);
        assert(lie_flow_request(lie_job_flow(jobs[i]),8)==LIE_FLOW_OK);
    }
    fake_barrier_release();
    wait_for_blocked(core,8);

    const bool exclusive=mode==LIE_SCHEDULE_COLD_EXCLUSIVE;
    const unsigned expected=mode==LIE_SCHEDULE_FAIR?7u:mode==LIE_SCHEDULE_SWEEP?3u:0u;
    unsigned admitted=0,chunks=0,released=0,inside=0,between=0,peak=0;
    unsigned done[2]={0};
    uint64_t ids[2]={0},owner=0,dispatch=0,serial=0;
    lie_schedule_event e;lie_schedule_event_init(&e);
    while(lie_core_trace_next(core,&e)==1){
        ++serial;
        assert(e.clock_valid&&e.serial==serial);
        if(e.kind==LIE_TRACE_ADMITTED){
            assert(admitted<2&&e.jobs[0]&&e.jobs[0]!=ids[0]);
            ids[admitted++]=e.jobs[0];
        }else if(e.kind==LIE_TRACE_COLD_PREFILL_ACQUIRED){
            assert(exclusive&&!owner&&released<admitted&&e.jobs[0]==ids[released]);
            owner=e.jobs[0];
        }else if(e.kind==LIE_TRACE_PREFILL_BEGIN){
            assert(!dispatch&&e.rows==1&&e.jobs[0]);
            dispatch=e.jobs[0];
            assert(!exclusive||owner==dispatch);
        }else if(e.kind==LIE_TRACE_PREFILL_END){
            const unsigned index=exclusive?chunks/4:chunks%2;
            assert(chunks<8&&index<admitted&&dispatch==ids[index]&&e.jobs[0]==dispatch);
            assert(e.status==LIE_OK&&e.tokens[0]==2);
            dispatch=0;
            assert(!exclusive||owner==e.jobs[0]);
            done[index]+=2;
            assert(e.positions[0]==done[index]);
            ++chunks;
        }else if(e.kind==LIE_TRACE_COLD_PREFILL_RELEASED){
            assert(owner&&owner==e.jobs[0]&&e.status==LIE_OK);
            assert(released<2&&done[released]==8);
            owner=0;
            ++released;
        }else if(e.kind==LIE_TRACE_DECODE_BEGIN){
            assert(!owner&&!dispatch);
            if((done[0]&&done[0]<8)||(done[1]&&done[1]<8))++inside;
            if(done[0]==8&&!done[1]){
                assert(e.rows==7);
                bool resumed=false;
                for(unsigned i=0;i<e.rows;++i){
                    assert(e.jobs[i]!=ids[1]);
                    if(e.jobs[i]==ids[0])resumed=true;
                }
                assert(resumed);
                ++between;
            }
            if(e.rows>peak)peak=e.rows;
        }
    }
    lie_schedule_info info=view(core);
    assert(info.counters_exact&&!info.trace_dropped&&!info.trace_pending&&info.trace_records==serial);
    assert(admitted==2&&chunks==8&&done[0]==8&&done[1]==8&&peak==8);
    assert(released==(exclusive?2u:0u)&&!owner&&inside==expected&&between==(exclusive?1u:0u));
    printf("Six plus two %s, decode during incomplete prefill %u, between owners %u, peak rows %u\n",
           exclusive?"cold-exclusive":mode==LIE_SCHEDULE_FAIR?"FAIR":"SWEEP",inside,between,peak);
    for(unsigned i=0;i<8;++i)lie_job_cancel(jobs[i]);
    for(unsigned i=0;i<8;++i){retired(jobs[i]);lie_job_release(jobs[i]);}
    stop(core);
}

static void cold_pause_and_batch(unsigned cold_count){
    lie_core *core=start_with(LIE_SCHEDULE_COLD_EXCLUSIVE,LIE_SCHEDULER_ROWS,0);
    assert(cold_count==1||cold_count==2);
    const unsigned peers=LIE_SCHEDULER_ROWS-cold_count;
    lie_job *decoding[LIE_SCHEDULER_ROWS];
    for(unsigned i=0;i<peers;++i)decoding[i]=submit(core,2,64);
    wait_for_blocked(core,peers);
    assert(lie_core_trace_enable(core,true,NULL)==LIE_OK);
    fake_barrier_arm_phase(FAKE_PREFILL);
    lie_job *a=submit_mode(core,8,64,1);fake_barrier_wait();
    lie_job *b=cold_count==2?submit_mode(core,6,64,3):NULL;
    int32_t tokens[]={1,1};
    lie_core_request request;lie_core_request_init(&request);
    request.kind=LIE_INPUT_TOKENS;request.tokens=tokens;request.token_count=2;
    lie_job *extra=NULL;
    assert(lie_core_submit(core,&request,&extra)==2 && !extra); /* queue_full */
    assert(lie_core_set_schedule_mode(core,LIE_SCHEDULE_SWEEP,NULL)==LIE_RESOURCE_LIMIT);
    for(unsigned i=0;i<peers;++i){
        release_output(decoding[i]);
        assert(lie_flow_request(lie_job_flow(decoding[i]),2)==LIE_FLOW_OK);
    }
    fake_barrier_release();
    lie_schedule_event event;lie_schedule_event_init(&event);
    uint64_t ids[2]={0};
    unsigned admitted=0,released=0,chunks=0;
    bool owns=false,decoded_between=false,decoded_all=false;
    for(unsigned spin=0;spin<5000&&!decoded_all;++spin){
        while(lie_core_trace_next(core,&event)==1){
            assert(event.clock_valid);
            if(event.kind==LIE_TRACE_ADMITTED){
                assert(admitted<cold_count);ids[admitted++]=event.jobs[0];
            }else if(event.kind==LIE_TRACE_COLD_PREFILL_ACQUIRED){
                assert(!owns && released<admitted && event.jobs[0]==ids[released]);
                owns=true;chunks=0;
            }else if(event.kind==LIE_TRACE_PREFILL_END){
                assert(owns && event.jobs[0]==ids[released] && event.status==LIE_OK);
                assert(event.positions[0]==2*(++chunks));
            }else if(event.kind==LIE_TRACE_COLD_PREFILL_RELEASED){
                assert(owns && event.jobs[0]==ids[released] && event.status==LIE_OK);
                assert(chunks==(released==0?4u:3u));
                owns=false;++released;
            }else if(event.kind==LIE_TRACE_DECODE_BEGIN){
                assert(!owns);
                if(released==1&&cold_count==2){assert(event.rows==peers+1);decoded_between=true;}
                if(released==cold_count&&event.rows==LIE_SCHEDULER_ROWS)decoded_all=true;
            }
        }
        if(!decoded_all)pause_short();
    }
    assert(admitted==cold_count&&released==cold_count&&decoded_all&&!view(core).trace_dropped);
    assert(cold_count==1||decoded_between);
    for(unsigned i=0;i<peers;++i)lie_job_cancel(decoding[i]);
    lie_job_cancel(a);
    if(b)lie_job_cancel(b);
    for(unsigned i=0;i<peers;++i){retired(decoding[i]);lie_job_release(decoding[i]);}
    retired(a);lie_job_release(a);
    if(b){retired(b);lie_job_release(b);}
    stop(core);
}

static void cold_cancel(void){
    lie_core *core=start_with(LIE_SCHEDULE_COLD_EXCLUSIVE,2,0);
    assert(lie_core_trace_enable(core,true,NULL)==LIE_OK);
    fake_barrier_arm_phase(FAKE_PREFILL);
    lie_job *a=submit(core,8,2);fake_barrier_wait();
    lie_job *b=submit(core,6,2);
    lie_job_cancel(a);
    fake_barrier_release();
    retired(a);retired(b);
    lie_schedule_event event;lie_schedule_event_init(&event);
    uint64_t owner=0;
    unsigned releases=0;
    bool decoded=false;
    while(lie_core_trace_next(core,&event)==1){
        if(event.kind==LIE_TRACE_COLD_PREFILL_ACQUIRED){
            assert(!owner);owner=event.jobs[0];
        }else if(event.kind==LIE_TRACE_COLD_PREFILL_RELEASED){
            assert(owner&&owner==event.jobs[0]);owner=0;
            assert(event.status==(releases?LIE_OK:LIE_CANCELLED));++releases;
        }else if(event.kind==LIE_TRACE_DECODE_BEGIN){
            assert(!owner&&releases==2);decoded=true;
        }
    }
    assert(releases==2&&decoded&&!view(core).trace_dropped);
    lie_job_release(a);lie_job_release(b);stop(core);
}

static void cold_fatal_prefill_retires_peers(void){
    const unsigned peers=LIE_SCHEDULER_ROWS-2;
    lie_core *core=start_with(LIE_SCHEDULE_COLD_EXCLUSIVE,LIE_SCHEDULER_ROWS,0);
    lie_job *decoding[LIE_SCHEDULER_ROWS];
    for(unsigned i=0;i<peers;++i)decoding[i]=submit(core,2,64);
    lie_core_info state;
    for(unsigned i=0;i<5000;++i){
        lie_core_snapshot(core,&state);
        if(state.output_blocked==peers)break;
        pause_short();
    }
    assert(state.output_blocked==peers);
    assert(lie_core_trace_enable(core,true,NULL)==LIE_OK);
    fake_barrier_arm_phase(FAKE_PREFILL);
    lie_job *owner=submit_mode(core,8,2,7); /* Mutating failure on the second chunk. */
    fake_barrier_wait();
    lie_job *waiting=submit(core,6,2);
    for(unsigned i=0;i<peers;++i){
        release_output(decoding[i]);
        assert(lie_flow_request(lie_job_flow(decoding[i]),2)==LIE_FLOW_OK);
    }
    fake_barrier_release();
    retired(owner);
    retired(waiting);
    for(unsigned i=0;i<peers;++i)retired(decoding[i]);
    for(unsigned i=0;i<5000;++i){
        lie_core_snapshot(core,&state);
        if(state.state==LIE_FAILED&&!state.active&&!state.queued)break;
        pause_short();
    }
    assert(state.state==LIE_FAILED&&!state.active&&!state.queued);
    assert(strstr(state.error,"synthetic_prefill_failure"));
    lie_job_info info;
    lie_job_snapshot(owner,&info);
    assert(info.finish==LIE_FINISH_BACKEND&&info.prefill_tokens==2&&!info.output_tokens);
    lie_job_snapshot(waiting,&info);
    assert(info.finish==LIE_FINISH_BACKEND&&!info.prefill_tokens&&!info.output_tokens);
    for(unsigned i=0;i<peers;++i){
        lie_job_snapshot(decoding[i],&info);
        assert(info.finish==LIE_FINISH_BACKEND);
        lie_job_release(decoding[i]);
    }
    lie_schedule_event event;lie_schedule_event_init(&event);
    uint64_t owner_id=0;
    unsigned chunks=0,releases=0;
    while(lie_core_trace_next(core,&event)==1){
        assert(event.kind!=LIE_TRACE_DECODE_BEGIN);
        if(event.kind==LIE_TRACE_COLD_PREFILL_ACQUIRED){
            assert(!owner_id);owner_id=event.jobs[0];
        }else if(event.kind==LIE_TRACE_PREFILL_END){
            assert(owner_id&&event.jobs[0]==owner_id&&chunks<2);
            assert(event.status==(chunks?LIE_BACKEND_FAILED:LIE_OK));
            ++chunks;
        }else if(event.kind==LIE_TRACE_COLD_PREFILL_RELEASED){
            assert(event.jobs[0]==owner_id&&chunks==2&&event.status==LIE_BACKEND_FAILED);
            ++releases;
        }
    }
    assert(owner_id&&chunks==2&&releases==1&&!view(core).trace_dropped);
    lie_job_release(owner);lie_job_release(waiting);stop(core);
}

static void isolated_prefill_scope(void){
    isolated_calls=0;
    lie_core *core=start_with(LIE_SCHEDULE_FAIR,LIE_SCHEDULER_ROWS,0);
    const lie_schedule_mode modes[]={LIE_SCHEDULE_FAIR,LIE_SCHEDULE_COLD_EXCLUSIVE,
                                     LIE_SCHEDULE_SWEEP,LIE_SCHEDULE_COLD_EXCLUSIVE};
    for(unsigned i=0;i<4;++i){
        assert(lie_core_set_schedule_mode(core,modes[i],NULL)==LIE_OK);
        lie_job *job=submit_mode(core,6,1,i==3?28:1); /* Synthetic prefill refusal. */
        retired(job);
        lie_job_info info;lie_job_snapshot(job,&info);
        if(i==3) assert(info.finish==LIE_FINISH_BACKEND && !info.prefill_tokens);
        else assert(info.prefill_tokens==6 && info.output_tokens==1);
        lie_job_release(job);
    }
    stop(core);
    assert(!isolated_sequence && isolated_calls==4);
    assert(isolated_at[0]==3 && isolated_at[1]==4 && isolated_at[2]==5 && isolated_at[3]==9);
    core=start_with(LIE_SCHEDULE_COLD_EXCLUSIVE,LIE_SCHEDULER_ROWS,1u<<20);
    lie_job *miss=submit(core,6,1);
    retired(miss);
    lie_job_release(miss);
    stop(core);
    assert(!isolated_sequence && isolated_calls==4);
}
/* Give successive users output budgets from eight tokens down to one.
 * All can then decode together after the eighth release. The one-token
 * case still tests immediate retirement. */
static void cold_fifo_at_capacity(bool keep_decoders){
    isolated_calls=0;
    lie_core *core=start_default(LIE_SCHEDULER_ROWS,0);
    lie_job *jobs[LIE_SCHEDULER_ROWS];
    assert(lie_core_trace_enable(core,true,NULL)==LIE_OK);
    fake_barrier_arm_phase(FAKE_PREFILL);
    jobs[0]=submit(core,6,keep_decoders ? LIE_SCHEDULER_ROWS : 1);
    fake_barrier_wait();
    for(unsigned i=1;i<LIE_SCHEDULER_ROWS;++i)
        jobs[i]=submit(core,6,keep_decoders ? LIE_SCHEDULER_ROWS-i : 1);
    fake_barrier_release();
    for(unsigned i=0;i<LIE_SCHEDULER_ROWS;++i)retired(jobs[i]);
    lie_schedule_event event;lie_schedule_event_init(&event);
    uint64_t ids[LIE_SCHEDULER_ROWS]={0};
    unsigned admitted=0,released=0,decoded=0,chunks=0;
    bool owns=false,in_prefill=false,in_decode=false;
    while(lie_core_trace_next(core,&event)==1){
        if(event.kind==LIE_TRACE_ADMITTED){
            assert(admitted<LIE_SCHEDULER_ROWS);
            ids[admitted++]=event.jobs[0];
        }else if(event.kind==LIE_TRACE_COLD_PREFILL_ACQUIRED){
            assert(!owns && released<admitted && event.jobs[0]==ids[released]);
            assert(!in_decode && released==decoded);
            owns=true;
            chunks=0;
        }else if(event.kind==LIE_TRACE_COLD_PREFILL_RELEASED){
            assert(owns && !in_prefill && chunks==3 && event.jobs[0]==ids[released] &&
                   event.positions[0]==6 && event.status==LIE_OK);
            owns=false;++released;
        }else if(event.kind==LIE_TRACE_PREFILL_BEGIN){
            assert(owns && !in_prefill && event.rows==1 && event.jobs[0]==ids[released]);
            assert(event.positions[0]==2*chunks && event.tokens[0]==2);
            in_prefill=true;
        }else if(event.kind==LIE_TRACE_PREFILL_END){
            assert(in_prefill && event.jobs[0]==ids[released] && event.status==LIE_OK);
            ++chunks;
            assert(event.positions[0]==2*chunks && event.tokens[0]==2);
            in_prefill=false;
        }else if(event.kind==LIE_TRACE_DECODE_BEGIN){
            assert(!owns && !in_decode && released==decoded+1);
            in_decode=true;
            assert(event.rows==(keep_decoders ? released : 1));
            for(unsigned i=released-event.rows;i<released;++i){
                unsigned hits=0;
                for(unsigned r=0;r<event.rows;++r)
                    hits+=event.jobs[r]==ids[i];
                assert(hits==1);
            }
            ++decoded;
        }else if(event.kind==LIE_TRACE_DECODE_END){
            assert(!owns && in_decode);
            in_decode=false;
        }
    }
    assert(!in_decode && !owns && !in_prefill);
    assert(admitted==LIE_SCHEDULER_ROWS&&released==admitted&&decoded==admitted);
    assert(!view(core).trace_dropped);
    for(unsigned i=0;i<LIE_SCHEDULER_ROWS;++i)lie_job_release(jobs[i]);
    stop(core);
}

/* Fill all slots while the first miss holds the provider. The same cache
 * is enabled for every request. Two suffixes share the restored seed but
 * cannot interleave with each other or with any of the cold prompts. */
static void mixed_ram_at_capacity(void){
    enum { FULL=1, SHORT_HIT=2, LONG_HIT=3, USERS=LIE_SCHEDULER_ROWS };
    const unsigned cached[USERS]={[FULL]=6, [SHORT_HIT]=6, [LONG_HIT]=6};
    const unsigned fresh[USERS]={8, 0, 2, 6, 8, 8, 8, 8};
    lie_core *core=start_default(USERS,1u<<20);
    lie_job *seed=submit(core,6,1);
    retired(seed);
    lie_job_release(seed);
    assert(lie_core_trace_enable(core,true,NULL)==LIE_OK);
    lie_job *jobs[USERS]={0};
    fake_barrier_arm_phase(FAKE_PREFILL);
    for(unsigned i=0;i<USERS;++i){
        int32_t tokens[]={1,1,1,1,1,1,2,2,2,2,2,2};
        if(!cached[i])tokens[1]=2+(int32_t)i;
        if(i==LONG_HIT)tokens[6]=3;
        lie_core_request r;lie_core_request_init(&r);
        r.kind=LIE_INPUT_TOKENS;r.tokens=tokens;
        r.token_count=cached[i]+fresh[i];r.max_tokens=1;
        assert(lie_core_submit(core,&r,&jobs[i])==LIE_OK);
        if(!i)fake_barrier_wait();
    }
    fake_barrier_release();
    for(unsigned i=0;i<USERS;++i){
        retired(jobs[i]);
        lie_job_info info;lie_job_snapshot(jobs[i],&info);
        assert(info.cached_tokens==cached[i]);
        assert(!info.ssd_cached_tokens && !info.live_cached_tokens);
        assert(info.prefill_tokens==fresh[i]);
        assert(info.output_tokens==1);
    }
    uint64_t ids[USERS]={0},cold=0,turn=0;
    bool pending=false;
    unsigned admitted=0,grants[USERS]={0},hits[USERS]={0},chunks[USERS]={0};
    lie_schedule_event e;lie_schedule_event_init(&e);
    while(lie_core_trace_next(core,&e)==1){
        if(e.kind==LIE_TRACE_ADMITTED){
            assert(admitted<USERS && e.jobs[0]);
            ids[admitted++]=e.jobs[0];
            continue;
        }
        if(e.kind==LIE_TRACE_DECODE_BEGIN){
            assert(!cold && !pending);
            continue;
        }
        if(e.kind!=LIE_TRACE_COLD_PREFILL_ACQUIRED && e.kind!=LIE_TRACE_COLD_PREFILL_RELEASED &&
           e.kind!=LIE_TRACE_PREFILL_REUSED && e.kind!=LIE_TRACE_PREFILL_BEGIN &&
           e.kind!=LIE_TRACE_PREFILL_END)continue;
        unsigned i=0;
        while(i<admitted && ids[i]!=e.jobs[0])++i;
        assert(e.rows==1 && i<admitted);
        if(e.kind==LIE_TRACE_PREFILL_REUSED){
            assert(cached[i] && e.tokens[0]==cached[i] && e.positions[0]==cached[i]);
            ++hits[i];
        }else if(e.kind==LIE_TRACE_COLD_PREFILL_ACQUIRED){
            assert(!cold && !turn && !cached[i]);
            cold=ids[i];
            ++grants[i];
        }else if(e.kind==LIE_TRACE_COLD_PREFILL_RELEASED){
            assert(cold==ids[i] && !turn && chunks[i]*2==fresh[i] && e.positions[0]==fresh[i]);
            cold=0;
        }else if(e.kind==LIE_TRACE_PREFILL_BEGIN){
            assert(!pending && (!turn || turn==ids[i]));
            assert(e.tokens[0]==2 && e.positions[0]==cached[i]+2*chunks[i]);
            assert(cached[i] ? hits[i]==1 && !cold : cold==ids[i]);
            turn=ids[i];
            pending=true;
        }else{
            assert(pending && turn==ids[i] && e.status==LIE_OK && e.tokens[0]==2);
            pending=false;
            ++chunks[i];
            assert(e.positions[0]==cached[i]+2*chunks[i] && chunks[i]*2<=fresh[i]);
            if(chunks[i]*2==fresh[i])turn=0;
        }
    }
    assert(admitted==USERS && !cold && !turn && !pending && !view(core).trace_dropped);
    for(unsigned i=0;i<USERS;++i){
        assert(grants[i]==(cached[i]==0));
        assert(hits[i]==(cached[i]!=0));
        assert(chunks[i]*2==fresh[i]);
        lie_job_release(jobs[i]);
    }
    stop(core);
}

static void validated_reuse(void){
    lie_core *core=start_with(LIE_SCHEDULE_COLD_EXCLUSIVE,2,1u<<20);
    assert(lie_core_trace_enable(core,true,NULL)==LIE_OK);
    lie_job *seed=submit(core,4,1);
    retired(seed);lie_job_release(seed);
    lie_job *full=submit(core,4,1);
    retired(full);
    lie_job *partial=submit(core,8,1);
    retired(partial);
    lie_job_info info;lie_job_snapshot(full,&info);
    assert(info.cached_tokens==4&&!info.prefill_tokens);
    lie_job_snapshot(partial,&info);
    assert(info.cached_tokens==4&&info.prefill_tokens==4);
    lie_schedule_event event;lie_schedule_event_init(&event);
    unsigned acquisitions=0,reuses=0;
    while(lie_core_trace_next(core,&event)==1){
        if(event.kind==LIE_TRACE_COLD_PREFILL_ACQUIRED)++acquisitions;
        if(event.kind==LIE_TRACE_PREFILL_REUSED){
            assert(event.tokens[0]==4&&event.positions[0]==4);++reuses;
        }
    }
    assert(acquisitions==1&&reuses==2&&!view(core).trace_dropped);
    lie_job_release(full);lie_job_release(partial);stop(core);
}

static void rejected_restore(void){
    lie_core *core=start_with(LIE_SCHEDULE_COLD_EXCLUSIVE,2,1u<<20);
    lie_job *seed=submit(core,4,1);
    retired(seed);lie_job_release(seed);
    fake_calls before=fake_calls_snapshot();
    assert(lie_core_trace_enable(core,true,NULL)==LIE_OK);
    fake_state_fault(3);
    lie_job *hit=submit(core,4,1);
    retired(hit);
    lie_job_info info;lie_job_snapshot(hit,&info);
    assert(info.finish==LIE_FINISH_BACKEND&&!info.cached_tokens&&!info.output_tokens);
    fake_calls after=fake_calls_snapshot();
    assert(after.restore==before.restore+1&&after.decode==before.decode&&after.prefill==before.prefill);
    lie_schedule_event event;lie_schedule_event_init(&event);
    unsigned failed_restores=0;
    while(lie_core_trace_next(core,&event)==1){
        assert(event.kind!=LIE_TRACE_PREFILL_REUSED&&event.kind!=LIE_TRACE_COLD_PREFILL_ACQUIRED);
        assert(event.kind!=LIE_TRACE_PREFILL_BEGIN&&event.kind!=LIE_TRACE_DECODE_BEGIN);
        if(event.kind==LIE_TRACE_RESTORE_END){assert(event.status!=LIE_OK);++failed_restores;}
    }
    assert(failed_restores==1&&!view(core).trace_dropped);
    lie_job_release(hit);stop(core);
}
int main(void){
    lie_diagnostics_info d;lie_diagnostics_info_init(&d);
    d.prefill.duration_ns=30;d.decode.duration_ns=50;
    lie_diagnostics_turn(&d,100,0,true);
    assert(d.valid&&d.owner_ns==100&&d.owner_other_ns==20);
    lie_diagnostics_turn(&d,10,0,true);assert(!d.valid); /* Never underflow a residual. */
    lie_diagnostics_info_init(&d);d.blocked_ns=UINT64_MAX;
    lie_diagnostics_add(&d,&d.blocked_ns,1);assert(!d.valid&&d.blocked_ns==UINT64_MAX);
    stop(start_default(1,0));
    order(LIE_SCHEDULE_FAIR);order(LIE_SCHEDULE_SWEEP);
    six_plus_two(LIE_SCHEDULE_FAIR);six_plus_two(LIE_SCHEDULE_SWEEP);
    six_plus_two(LIE_SCHEDULE_COLD_EXCLUSIVE);
    cancel_trace(FAKE_PREFILL);cancel_trace(FAKE_DECODE);invalid_frontier_trace();batch_trace();
    cold_pause_and_batch(1);cold_pause_and_batch(2);cold_cancel();
    isolated_prefill_scope();
    for(unsigned keep=0;keep<2;++keep){
        cold_fifo_at_capacity(keep!=0);
        assert(!isolated_sequence && isolated_calls==3*LIE_SCHEDULER_ROWS);
        for(unsigned i=0;i<3*LIE_SCHEDULER_ROWS;++i)assert(isolated_at[i]==i);
    }
    mixed_ram_at_capacity();validated_reuse();rejected_restore();cold_fatal_prefill_retires_peers();
    puts("Mixed arrivals, live controls, cancelled/faulted frontiers and batch trace: PASS (NOT-INFERENCE)");}
