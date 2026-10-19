/* SPDX-License-Identifier: MIT */
/* CPU control fixtures only; no model forward or numerical parity claim. */
#include "lie/sequence_policy.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static int model, other_model, identities[LIE_DECODE_MAX_ROWS];
static lie_sequence_frontier row(unsigned i) {
    return (lie_sequence_frontier){.sequence=&identities[i],.model=&model,
        .position=4+i,.context=32,.vocab=16,.valid=1,.forced_token=-1};
}
static void batch_admission(void) {
    const unsigned widths[]={1,2,4,8};lie_error e={0};
    for(size_t w=0;w<sizeof(widths)/sizeof(*widths);++w) {
        unsigned n=widths[w];lie_sequence_frontier rows[LIE_DECODE_MAX_ROWS];
        uint32_t limits[LIE_DECODE_MAX_ROWS];
        for(unsigned i=0;i<n;++i){rows[i]=row(i);limits[i]=1+i%4;}
        rows[n-1].context=rows[n-1].position+1;
        lie_sequence_decode_plan plan;
        assert(lie_sequence_plan_decode(rows,limits,n,n,4,&plan,&e)==LIE_OK);
        assert(plan.active==n&&plan.count==n);
        for(unsigned i=0;i<n;++i){assert(plan.indices[i]==i);assert(plan.rows[i].position==4+i);}
        assert(plan.maximum[n-1]==rows[n-1].context);
        /* Cancelled rows stay in the cohort identity, but consume no work.
         * A later row keeps its original mapping and independent reservation. */
        rows[0].cancelled=1;rows[0].position=0;rows[0].valid=0;
        assert(lie_sequence_plan_decode(rows,limits,n,n,4,&plan,&e)==LIE_OK);
        assert(plan.active==n-1);
        for(unsigned i=0;i<plan.active;++i)assert(plan.indices[i]==i+1);
        for(unsigned i=0;i<n;++i)rows[i].cancelled=1;
        assert(lie_sequence_plan_decode(rows,limits,n,n,4,&plan,&e)==LIE_OK&&!plan.active);
    }
    lie_sequence_frontier rows[]={row(0),row(1)};
    uint32_t limits[]={1,4};lie_sequence_decode_plan p;
    rows[1].position=UINT32_MAX-1;rows[1].context=UINT32_MAX;
    assert(lie_sequence_plan_decode(rows,limits,2,2,4,&p,&e)==LIE_OK);
    assert(p.maximum[1]==UINT32_MAX);
    rows[1].forced_token=3;
    assert(lie_sequence_plan_decode(rows,limits,2,2,4,&p,&e)==LIE_INVALID&&!p.active&&!p.count);
    limits[1]=1;
    assert(lie_sequence_plan_decode(rows,limits,2,2,4,&p,&e)==LIE_OK);
    rows[1].model=&other_model;
    assert(lie_sequence_plan_decode(rows,limits,2,2,4,&p,&e)==LIE_INVALID&&!p.active);
    rows[1]=rows[0];rows[1].cancelled=1;
    assert(lie_sequence_plan_decode(rows,limits,2,2,4,&p,&e)==LIE_INVALID&&!p.count);
    rows[1]=row(1);rows[1].stopped=1;
    assert(lie_sequence_plan_decode(rows,limits,2,2,4,&p,&e)==LIE_INVALID&&!p.count);
    rows[1]=row(1);
    assert(lie_sequence_plan_decode(rows,limits,2,1,4,&p,&e)==LIE_INVALID);
    limits[1]=0;
    assert(lie_sequence_plan_decode(rows,limits,2,2,4,&p,&e)==LIE_INVALID);
}
static void prefix_frontiers(void) {
    lie_error e={0};lie_sequence_frontier s=row(0);s.position=0;
    const int32_t ids[]={0,1,2,3,4,5}, changed[]={0,1,3,2,4,5};
    assert(lie_sequence_check_prefill(&s,NULL,0,ids,4,4,&e)==LIE_OK);
    s.position=4;
    assert(lie_sequence_check_prefill(&s,ids,4,ids,6,2,&e)==LIE_OK);
    assert(lie_sequence_check_prefill(&s,ids,4,ids,4,2,&e)==LIE_OK); /* Exact restored frontier. */
    assert(lie_sequence_check_prefill(&s,ids,4,changed,6,2,&e)==LIE_INVALID);
    assert(lie_sequence_check_prefill(&s,ids,4,ids,6,1,&e)==LIE_INVALID);
    assert(lie_sequence_check_prefill(&s,ids,4,ids,3,2,&e)==LIE_INVALID);
    assert(lie_sequence_check_prefill(&s,ids,3,ids,6,3,&e)==LIE_INVALID);
    s.vocab=5;
    assert(lie_sequence_check_prefill(&s,ids,4,ids,6,2,&e)==LIE_INVALID);
    s.vocab=16;s.cancelled=1;
    assert(lie_sequence_check_prefill(&s,ids,4,ids,6,2,&e)==LIE_CANCELLED);
    s.cancelled=0;s.stopped=1;
    assert(lie_sequence_check_prefill(&s,ids,4,ids,6,2,&e)==LIE_INVALID);
}
static void completed_frontiers(void) {
    lie_error e={0};lie_sequence_frontier s=row(0);
    const int32_t ids[]={3,4,5,6}, bad[]={3,-1};
    assert(lie_sequence_check_decode(&s,4,ids,4,0,8,&e)==LIE_OK);
    assert(lie_sequence_check_decode(&s,4,ids,2,1,6,&e)==LIE_OK);
    assert(lie_sequence_check_decode(&s,1,NULL,0,1,4,&e)==LIE_OK); /* Natural EOS. */
    assert(lie_sequence_check_decode(&s,1,NULL,0,0,4,&e)==LIE_BACKEND_FAILED);
    assert(lie_sequence_check_decode(&s,1,ids,2,0,6,&e)==LIE_BACKEND_FAILED);
    assert(lie_sequence_check_decode(&s,4,ids,4,0,9,&e)==LIE_BACKEND_FAILED);
    assert(lie_sequence_check_decode(&s,4,bad,2,0,6,&e)==LIE_BACKEND_FAILED);
    s.context=5;
    assert(lie_sequence_check_decode(&s,4,ids,2,0,6,&e)==LIE_BACKEND_FAILED);
    s.position=UINT32_MAX-1;s.context=UINT32_MAX;
    assert(lie_sequence_check_decode(&s,4,ids,1,0,UINT32_MAX,&e)==LIE_OK);
    assert(lie_sequence_check_decode(&s,4,ids,2,0,0,&e)==LIE_BACKEND_FAILED);
}
static void mtp_counter_frontiers(void) {
    lie_error e={0};uint64_t drafted=99,accepted=99;
    assert(lie_sequence_mtp_counter_delta(10,7,13,9,&drafted,&accepted,&e)==LIE_OK);
    assert(drafted==3&&accepted==2);
    assert(lie_sequence_mtp_counter_delta(13,9,13,9,&drafted,&accepted,&e)==LIE_OK);
    assert(!drafted&&!accepted);
    drafted=99;accepted=98;
    assert(lie_sequence_mtp_counter_delta(10,7,9,8,&drafted,&accepted,&e)==LIE_BACKEND_FAILED);
    assert(!strcmp(e.message,"MTP counters went backwards")&&drafted==99&&accepted==98);
    assert(lie_sequence_mtp_counter_delta(10,7,11,6,&drafted,&accepted,&e)==LIE_BACKEND_FAILED);
    assert(drafted==99&&accepted==98);
    assert(lie_sequence_mtp_counter_delta(10,7,11,8,NULL,&accepted,&e)==LIE_INVALID);
}
static void completed_prefill(void) {
    lie_sequence_frontier before=row(0),after=before;lie_error e={0};
    after.position=8;
    assert(lie_sequence_check_prefill_complete(&before,&after,8,8,&e)==LIE_OK);
    after.cancelled=1;
    assert(lie_sequence_check_prefill_complete(&before,&after,8,8,&e)==LIE_CANCELLED);
    after.position=7;
    assert(lie_sequence_check_prefill_complete(&before,&after,8,8,&e)==LIE_BACKEND_FAILED);
    after=before;
    // An exact restored boundary is a valid completed no-op.
    assert(lie_sequence_check_prefill_complete(&before,&after,4,4,&e)==LIE_OK);
    assert(lie_sequence_check_prefill_complete(&before,&after,4,3,&e)==LIE_BACKEND_FAILED);
    after.model=&other_model;
    assert(lie_sequence_check_prefill_complete(&before,&after,4,4,&e)==LIE_BACKEND_FAILED);
    after=before;after.sequence=&identities[1];
    assert(lie_sequence_check_prefill_complete(&before,&after,4,4,&e)==LIE_BACKEND_FAILED);
    after=before;after.valid=0;
    assert(lie_sequence_check_prefill_complete(&before,&after,4,4,&e)==LIE_BACKEND_FAILED);
    after=before;after.context++;
    assert(lie_sequence_check_prefill_complete(&before,&after,4,4,&e)==LIE_BACKEND_FAILED);
    before.position=0;after=before;after.position=1;
    assert(lie_sequence_check_prefill_complete(&before,&after,1,1,&e)==LIE_OK);
    before.position=UINT32_MAX-1;before.context=UINT32_MAX;after=before;after.position++;
    assert(lie_sequence_check_prefill_complete(&before,&after,UINT32_MAX,UINT32_MAX,&e)==LIE_OK);
}
static void live_frontiers(void) {
    lie_error e={0};
    const int32_t physical[]={3,4,5,6}, changed[]={3,4,6,5};
    assert(lie_sequence_check_live_admission(true,false,&e)==LIE_OK);
    assert(lie_sequence_check_live_admission(false,true,&e)==LIE_UNSUPPORTED);
    assert(!strcmp(e.message,"live reuse requires plain AR state"));
    assert(lie_sequence_check_live_admission(true,true,&e)==LIE_CANCELLED);
    assert(!strcmp(e.message,"cancelled live state"));
    assert(lie_sequence_check_live(true,4,physical,4,physical,4,&e)==LIE_OK);
    assert(lie_sequence_check_live(true,4,physical,4,changed,4,&e)==LIE_BACKEND_FAILED);
    assert(!strcmp(e.message,"resident physical frontier mismatch"));
    assert(lie_sequence_check_live(true,4,physical,3,physical,4,&e)==LIE_BACKEND_FAILED);
    assert(lie_sequence_check_live(false,4,physical,4,physical,4,&e)==LIE_BACKEND_FAILED);
    assert(lie_sequence_check_live(true,0,NULL,0,NULL,0,&e)==LIE_OK);
    assert(lie_sequence_check_live(true,0,NULL,1,NULL,0,&e)==LIE_INVALID);
}
static void setup_admission(void) {
    lie_error e={0};
    unsigned char scope[32]={1};
    lie_sequence_setup_state state={0};
    assert(lie_sequence_check_prefill_options(4,4,scope,&e)==LIE_OK);
    assert(lie_sequence_check_prefill_options(5,4,scope,&e)==LIE_INVALID);
    memset(scope,0,sizeof(scope));
    assert(lie_sequence_check_prefill_options(4,4,scope,&e)==LIE_INVALID);
    assert(!strcmp(e.message,"invalid sequence prefill configuration"));
    scope[31]=1;
    assert(lie_sequence_check_prefill_options(4,4,scope,&e)==LIE_OK);
    assert(lie_sequence_check_prefill_setup(&state,&e)==LIE_OK);
    state.position=4;
    assert(lie_sequence_check_prefill_setup(&state,&e)==LIE_INVALID);
    assert(!strcmp(e.message,"prefill configuration must precede inference"));
    state.live_configuring=true;
    assert(lie_sequence_check_prefill_setup(&state,&e)==LIE_OK);
    state.prefill_chunk=4;
    assert(lie_sequence_check_prefill_setup(&state,&e)==LIE_INVALID);
    state.prefill_chunk=0;
    assert(lie_sequence_check_eos_setup(LIE_EOS_IGNORE,&state,&e)==LIE_OK);
    state.constrained=true;
    assert(lie_sequence_check_eos_setup(LIE_EOS_IGNORE,&state,&e)==LIE_INVALID);
    assert(!strcmp(e.message,"invalid EOS policy or started sequence"));
    assert(lie_sequence_check_eos_setup(LIE_EOS_STOP,&state,&e)==LIE_OK);
    state.sampling_started=true;
    assert(lie_sequence_check_eos_setup(LIE_EOS_STOP,&state,&e)==LIE_INVALID);
}
static void generation_setup(void) {
    lie_error e={0};lie_sequence_setup_state state={0};
    lie_generation_options options={.abi_version=LIE_GENERATION_ABI,
        .struct_bytes=sizeof(options),.top_p=1,.seed=-1};
    assert(lie_generation_numeric_valid(&options));
    assert(lie_sequence_check_generation_setup(&state,&options,&e)==LIE_OK);
    options.frequency_penalty=-2;options.presence_penalty=2;
    options.temperature=2;options.min_p=1;
    assert(lie_generation_numeric_valid(&options));
    options.temperature=NAN;
    assert(!lie_generation_numeric_valid(&options));
    assert(lie_sequence_check_generation_setup(&state,&options,&e)==LIE_INVALID);
    assert(!strcmp(e.message,"invalid generation controls or started sequence"));
    options.temperature=0;
    state.position=4;
    assert(lie_sequence_check_generation_setup(&state,&options,&e)==LIE_INVALID);
    state.live_configuring=true;
    assert(lie_sequence_check_generation_setup(&state,&options,&e)==LIE_OK);
    options.abi_version++;
    assert(lie_sequence_check_generation_setup(&state,&options,&e)==LIE_INVALID);
}
static void remaining_host_admission(void) {
    lie_error e={0};lie_sequence_setup_state state={.position=4};
    assert(lie_sequence_check_constraint_setup(&state,true,&e)==LIE_INVALID);
    assert(!strcmp(e.message,"generation already started"));
    state.live_configuring=true;
    assert(lie_sequence_check_constraint_setup(&state,false,&e)==LIE_INVALID);
    assert(!strcmp(e.message,"fixed-budget decode cannot use constraints"));
    assert(lie_sequence_check_constraint_setup(&state,true,&e)==LIE_OK);
    assert(lie_sequence_check_forced_token_range(3,4,&e)==LIE_OK);
    assert(lie_sequence_check_forced_token_range(4,4,&e)==LIE_INVALID);
    assert(!strcmp(e.message,"forced token frontier unavailable"));
    lie_sequence_frontier f=row(0);
    assert(lie_sequence_check_forced_token_frontier(&f,false,&e)==LIE_OK);
    assert(lie_sequence_check_forced_token_frontier(&f,true,&e)==LIE_INVALID);
    f.forced_token=2;
    assert(lie_sequence_check_forced_token_frontier(&f,false,&e)==LIE_INVALID);
    f.forced_token=-1;f.position=0;
    assert(lie_sequence_check_forced_token_frontier(&f,false,&e)==LIE_INVALID);
    state.stopped=true;
    assert(lie_sequence_check_source_state(&state,false,&e)==LIE_OK);
    assert(lie_sequence_check_source_state(&state,true,&e)==LIE_INVALID);
    assert(!strcmp(e.message,"non-prefix state destination"));
    state.stopped=false;state.sampling_started=true;
    assert(lie_sequence_check_source_state(&state,true,&e)==LIE_INVALID);
}
static void control_transitions(void) {
    lie_sequence_control c;lie_error e={0};
    lie_sequence_frontier f=row(0);
    unsigned char scope[32]={1},original[32]={1};
    lie_sequence_control_init(&c);
    assert(!c.stopped&&!c.sampling_started&&!c.live_configuring&&c.forced_token==-1);
    assert(c.stop_at_eos&&c.terminal_token==-1&&!c.prefill_chunk);
    assert(lie_sequence_control_chunk(&c,2048)==2048);
    lie_sequence_setup_state setup={0};
    assert(lie_sequence_check_prefill_options(1024,2048,scope,&e)==LIE_OK);
    assert(lie_sequence_check_prefill_setup(&setup,&e)==LIE_OK);
    lie_sequence_control_configure_prefill(&c,1024,scope);
    scope[0]=2;
    assert(c.prefill_chunk==1024&&lie_sequence_control_chunk(&c,2048)==1024);
    assert(!memcmp(c.prefill_scope,original,sizeof(original)));
    setup.prefill_chunk=c.prefill_chunk;
    assert(lie_sequence_check_prefill_setup(&setup,&e)==LIE_INVALID);
    lie_sequence_control_set_eos(&c,LIE_EOS_IGNORE);
    assert(!c.stop_at_eos);
    assert(lie_sequence_check_constraint_setup(&setup,c.stop_at_eos,&e)==LIE_INVALID);
    c.terminal_token=7;assert(lie_sequence_control_terminal(&c)==-1);
    lie_sequence_control_begin_live(&c);
    assert(c.live_configuring&&!c.sampling_started&&c.stop_at_eos);
    assert(c.terminal_token==-1&&!c.prefill_chunk);
    assert(!memcmp(c.prefill_scope,(unsigned char[32]){0},32));
    lie_sequence_control_begin_prefill(&c);
    assert(!c.live_configuring);
    lie_sequence_control_begin_sampling(&c);
    lie_sequence_control_force_token(&c,3);
    f.stopped=c.stopped;f.forced_token=c.forced_token;
    assert(lie_sequence_check_forced_token_frontier(&f,false,&e)==LIE_INVALID);
    assert(lie_sequence_check_decode(&f,1,(int32_t[]){3},1,1,6,&e)==LIE_BACKEND_FAILED);
    assert(c.forced_token==3&&!c.stopped); /* Refused completion cannot consume control. */
    assert(lie_sequence_check_decode(&f,1,(int32_t[]){3},1,1,5,&e)==LIE_OK);
    lie_sequence_control_complete_decode(&c,true);
    c.terminal_token=7;
    assert(lie_sequence_control_terminal(&c)==7);
    f.stopped=c.stopped;f.forced_token=c.forced_token;
    assert(lie_sequence_plan_decode(&f,(uint32_t[]){1},1,1,1,
        &(lie_sequence_decode_plan){0},&e)==LIE_INVALID);
    lie_sequence_control_begin_live(&c);
    assert(!c.stopped&&!c.sampling_started&&c.live_configuring&&c.forced_token==-1);
    f.stopped=c.stopped;f.forced_token=c.forced_token;
    assert(lie_sequence_check_forced_token_frontier(&f,false,&e)==LIE_OK);
}
int main(void) {
    batch_admission();prefix_frontiers();completed_frontiers();mtp_counter_frontiers();completed_prefill();
    live_frontiers();setup_admission();generation_setup();remaining_host_admission();
    control_transitions();
    puts("C17 sequence policy: CPU admission/frontier controls passed; no inference");
    return 0;
}
