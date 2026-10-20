/* SPDX-License-Identifier: MIT */
/* Shared controller with deferred, explicitly synthetic execution. No forward. */
#include "lie/generation.h"
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct {
    lie_execution_state state;int32_t input[64],candidate[8];float logits[4];uint16_t bf16[4];
    unsigned begins,advances,resolves,retired,gate,bits,fault,bad,late_cancel,mode,state_windows,native,async,committing;int32_t token;
    lie_flow *flow;
    unsigned prepares,prompt_length,output_limit,cancel_prepare;
} model;
static lie_error error;static unsigned fail_allocation,allocations;
void *__real_calloc(size_t,size_t);
void *__wrap_calloc(size_t n,size_t z) { ++allocations;if(fail_allocation && !--fail_allocation)return NULL;return __real_calloc(n,z); }
static int fault(model *m,unsigned f) { if(m->fault!=f)return 0;m->fault=0;return 1; }
static void ok(lie_status r) { if(r!=LIE_OK)fprintf(stderr,"Generation: %u %s\n",(unsigned)r,error.message);assert(r==LIE_OK); }
static lie_status snapshot(void *p,lie_execution_state *out,lie_error *e) { (void)e;model *m=p;if(fault(m,1))return LIE_BACKEND_FAILED;*out=m->state;if(m->bad==1 && out->phase==LIE_EXECUTION_READY)++out->position;return LIE_OK; }
static lie_status begin(void *p,const int32_t *ids,uint32_t n,uint32_t mode,uint64_t *ticket,uint32_t *accepted,lie_error *e) {
    (void)e;model *m=p;assert(m->state.phase==LIE_EXECUTION_IDLE && n<=8);assert(mode<=LIE_EXECUTION_PREFILL_STATE);if(mode==LIE_EXECUTION_DECODE)assert(n==1);m->mode=mode;m->state_windows+=mode==LIE_EXECUTION_PREFILL_STATE;++m->begins;
    memcpy(m->candidate,ids,n*4);m->state.rows=n;m->state.phase=LIE_EXECUTION_RUNNABLE;m->state.outcome=LIE_OK;
    *ticket=++m->state.ticket;*accepted=1;if(fault(m,2))return LIE_BACKEND_FAILED;return LIE_OK;
}
static lie_status advance(void *p,uint64_t ticket,lie_error *e) {
    (void)e;model *m=p;assert(ticket==m->state.ticket);++m->advances;if(fault(m,3))return LIE_BACKEND_FAILED;
    if(m->committing) {
        if(m->gate){memcpy(m->input+m->state.position,m->candidate,m->state.rows*4);m->state.position+=m->state.rows;m->state.rows=0;m->state.phase=LIE_EXECUTION_IDLE;m->committing=0;}
        return LIE_OK;
    }
    if(m->state.phase==LIE_EXECUTION_RUNNABLE)m->state.phase=LIE_EXECUTION_WAIT_DEVICE;
    else if(m->gate)m->state.phase=LIE_EXECUTION_READY;
    return LIE_OK;
}
static lie_status cancel(void *p,uint64_t ticket,lie_error *e) { (void)e;model *m=p;assert(ticket==m->state.ticket);m->state.outcome=LIE_CANCELLED;return LIE_OK; }
static lie_status logits(void *p,uint64_t ticket,lie_execution_logits *out,lie_error *e) {
    (void)e;model *m=p;assert(ticket==m->state.ticket && m->state.phase==LIE_EXECUTION_READY && m->mode!=LIE_EXECUTION_PREFILL_STATE);if(fault(m,4))return LIE_BACKEND_FAILED;
    if(m->native) { *out=(lie_execution_logits){&m->token,m->bad==2?2:1,LIE_LOGITS_TOKEN};return LIE_OK; }
    *out=(lie_execution_logits){m->bits?(const void*)m->bf16:m->logits,m->bad==2?3:4,m->bits?LIE_LOGITS_BF16:LIE_LOGITS_F32};return LIE_OK;
}
static lie_status resolve(void *p,uint64_t ticket,uint32_t accept,lie_error *e) {
    (void)e;model *m=p;assert(ticket==m->state.ticket && m->state.phase==LIE_EXECUTION_READY);if(fault(m,5))return LIE_BACKEND_FAILED;++m->resolves;
    if(accept && m->async){m->committing=1;m->gate=0;m->state.phase=LIE_EXECUTION_WAIT_DEVICE;return LIE_OK;}
    if(accept) { assert(m->state.outcome==LIE_OK);memcpy(m->input+m->state.position,m->candidate,m->state.rows*4);m->state.position+=m->state.rows;if(m->bad==3)++m->state.position; }
    m->state.rows=0;m->state.phase=LIE_EXECUTION_IDLE;if(m->late_cancel)assert(lie_flow_cancel(m->flow)==LIE_FLOW_OK);return LIE_OK;
}
static lie_status retire(void *p,uint32_t *done,lie_execution_phase *wait,lie_error *e) {
    (void)e;model *m=p;if(fault(m,6))return LIE_BACKEND_FAILED;
    if(!m->gate) { *done=0;*wait=LIE_EXECUTION_WAIT_DEVICE;return LIE_OK; }
    ++m->retired;m->state.phase=LIE_EXECUTION_RETIRED;m->state.rows=0;*done=1;return LIE_OK;
}
static int descriptor(void *p,unsigned n) { (void)p;(void)n;return -1; }
static lie_status configure(void *p,const lie_sampling *o,uint32_t *selected,lie_error *e) { (void)o;(void)e;model *m=p;if(m->native==3)return LIE_BACKEND_FAILED;*selected=m->native==2?2:1;return LIE_OK; }
static lie_execution binding(model *m) { return (lie_execution){LIE_EXECUTION_ABI,sizeof(lie_execution),4,64,3,m,NULL,snapshot,begin,advance,cancel,logits,resolve,retire,descriptor,m->native?configure:NULL}; }
static lie_status prepare(void *p,uint32_t prompt,uint32_t outputs,lie_error *e) {
    (void)e;model *m=p;assert(!m->begins && !m->prepares && !m->state.position && !m->state.rows);
    lie_flow_state fs;assert(lie_flow_snapshot(m->flow,&fs)==LIE_FLOW_OK && fs.in_flight==1 && !fs.dispatch_started);
    ++m->prepares;m->prompt_length=prompt;m->output_limit=outputs;
    if(m->cancel_prepare)assert(lie_flow_cancel(m->flow)==LIE_FLOW_OK);
    return fault(m,7)?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_flow *flow(void) { lie_flow *f=NULL;lie_flow_options o={1,sizeof(lie_generator_token),4096};assert(lie_flow_create(&o,&f)==LIE_FLOW_OK);return f; }
static lie_generator_options options(void) { return (lie_generator_options){.sampling={0,0,1,0},.max_tokens=3,.memory_budget_bytes=8192}; }
static model initial(void) { return (model){.logits={0,2,1,0},.bf16={0,0x4000,0x3f80,0},.gate=1}; }
static lie_generator_state state(lie_generator *g) { lie_generator_state s;ok(lie_generator_snapshot(g,&s,&error));return s; }
static lie_generator *create(model *m,lie_flow *f,lie_generator_options o) {
    lie_execution x=binding(m);int32_t ids[]={2,3,2,3,2,3,2};lie_generator *g=NULL;m->flow=f;
    ok(lie_generator_create(&x,ids,7,&o,f,&g,&error));ids[0]=0;return g;
}
static void step(lie_generator *g) { ok(lie_generator_advance(g,&error)); }
static void pump(lie_generator *g,lie_generator_phase target) { for(unsigned i=0;i<128 && state(g).phase!=target;++i)step(g);assert(state(g).phase==target); }
static void drop(lie_generator **g,lie_flow **f) { ok(lie_generator_close(g,&error));assert(!*g);lie_flow_event e;assert(lie_flow_next(*f,&e)==LIE_FLOW_OK && e.end!=LIE_FLOW_ACTIVE);assert(lie_flow_destroy(f)==LIE_FLOW_OK); }
static void *foreign(void *arg) { lie_generator *g=arg;lie_generator_state s;assert(lie_generator_snapshot(g,&s,NULL)==LIE_WRONG_OWNER && lie_generator_advance(g,NULL)==LIE_WRONG_OWNER && lie_generator_close(&g,NULL)==LIE_WRONG_OWNER);return NULL; }
static void success(unsigned bits,unsigned stop,unsigned keep) {
    model m=initial();m.bits=bits;lie_flow *f=flow();lie_generator_options o=options();o.keep_prefill_logits=keep;if(stop) { o.stop_count=1;o.stop_ids[0]=1; }
    lie_generator *g=create(&m,f,o);unsigned before=allocations;
    step(g);assert(!m.begins && state(g).phase==LIE_GENERATOR_WAIT_CREDIT);
    assert(lie_generator_close(&g,&error)==LIE_INVALID);pthread_t t;assert(!pthread_create(&t,NULL,foreign,g) && !pthread_join(t,NULL));
    assert(lie_flow_request(f,8)==LIE_FLOW_OK);step(g);
    for(unsigned i=0;i<(stop?1u:3u);++i) {
        for(unsigned j=0;j<128;++j) { lie_flow_state fs;assert(lie_flow_snapshot(f,&fs)==LIE_FLOW_OK);if(fs.queued || state(g).phase==LIE_GENERATOR_DONE)break;step(g); }
        if(stop)break;
        lie_flow_state fs;assert(lie_flow_snapshot(f,&fs)==LIE_FLOW_OK && fs.queued==1);
        if(i<2) { unsigned begin_count=m.begins;step(g);assert(state(g).phase==LIE_GENERATOR_WAIT_CREDIT && begin_count==m.begins); }
        lie_flow_event event;assert(lie_flow_next(f,&event)==LIE_FLOW_OK && event.end==LIE_FLOW_ACTIVE && event.bytes==sizeof(lie_generator_token) && event.tokens==1 && event.token_offset==i);
        lie_generator_token value;memcpy(&value,event.data,sizeof(value));assert(value.token==1 && value.position==7+i && value.ordinal==i);
        if(i<2) { unsigned begin_count=m.begins;step(g);assert(begin_count==m.begins); }
        assert(lie_flow_release(f,event.ticket)==LIE_FLOW_OK);
    }
    lie_generator_state s=state(g);assert(s.phase==LIE_GENERATOR_DONE && s.prefilled==7 && s.prefill_windows==3 && s.decode_windows==(stop?0:2) && s.position==(stop?7:9));
    assert(s.output_tokens==(stop?0:3) && s.sampled_tokens==(stop?1:3) && s.finish==(stop?LIE_GENERATOR_STOP:LIE_GENERATOR_LENGTH));
    assert(m.state_windows==(keep?0:2));
    const int32_t expected[]={2,3,2,3,2,3,2,1,1};assert(!memcmp(m.input,expected,s.position*4));assert(allocations==before);drop(&g,&f);
}
static void cancellations(void) {
    for(unsigned where=0;where<4;++where) {
        model m=initial();lie_flow *f=flow();lie_generator *g=create(&m,f,options());
        if(where) { assert(lie_flow_request(f,1)==LIE_FLOW_OK);step(g);pump(g,LIE_GENERATOR_WAIT_DEVICE); }
        if(where==2) { step(g);assert(m.state.phase==LIE_EXECUTION_READY); }
        if(where==3) {
            for(unsigned i=0;i<128 && (m.state.position!=6 || m.state.phase!=LIE_EXECUTION_READY);++i)step(g);
            assert(m.state.position==6 && m.state.phase==LIE_EXECUTION_READY);m.late_cancel=1;step(g);
        }
        else assert(lie_flow_cancel(f)==LIE_FLOW_OK);
        if(where==1) {
            m.gate=0;step(g);lie_flow_event event;assert(lie_flow_next(f,&event)==LIE_FLOW_WOULD_BLOCK && state(g).reserved && state(g).active);m.gate=1;
        }
        pump(g,LIE_GENERATOR_DONE);lie_generator_state s=state(g);assert(!s.output_tokens && s.finish==LIE_GENERATOR_CANCEL && !s.active && !s.reserved);
        assert(m.state.position==(where==3?7:0));if(!where)assert(!m.begins);drop(&g,&f);
    }
    model m=initial();lie_flow *f=flow();lie_generator *g=create(&m,f,options());assert(lie_flow_request(f,1)==LIE_FLOW_OK);step(g);pump(g,LIE_GENERATOR_WAIT_CREDIT);
    lie_flow_event event;assert(lie_flow_next(f,&event)==LIE_FLOW_OK && event.end==LIE_FLOW_ACTIVE);lie_generator_token output;memcpy(&output,event.data,sizeof(output));
    assert(lie_flow_cancel(f)==LIE_FLOW_OK);pump(g,LIE_GENERATOR_DONE);assert(state(g).output_tokens==1 && !memcmp(&output,event.data,sizeof(output)));
    assert(lie_flow_release(f,event.ticket)==LIE_FLOW_OK);drop(&g,&f);
    m=initial();f=flow();g=create(&m,f,options());assert(lie_flow_request(f,1)==LIE_FLOW_OK);step(g);
    m.state.outcome=LIE_CANCELLED;pump(g,LIE_GENERATOR_DONE);assert(state(g).finish==LIE_GENERATOR_CANCEL && !state(g).position);drop(&g,&f);
}
static void stop_after_output(void) {
    model m=initial();lie_flow *f=flow();lie_generator_options o=options();o.stop_count=1;o.stop_ids[0]=2;lie_generator *g=create(&m,f,o);
    assert(lie_flow_request(f,2)==LIE_FLOW_OK);step(g);pump(g,LIE_GENERATOR_WAIT_CREDIT);assert(state(g).output_tokens==1 && state(g).pending_token==1);
    lie_flow_event event;assert(lie_flow_next(f,&event)==LIE_FLOW_OK && event.end==LIE_FLOW_ACTIVE);assert(lie_flow_release(f,event.ticket)==LIE_FLOW_OK);
    m.logits[2]=3;step(g);pump(g,LIE_GENERATOR_DONE);lie_generator_state s=state(g);assert(s.output_tokens==1 && s.sampled_tokens==2 && s.pending_token==-1 && s.position==8 && s.finish==LIE_GENERATOR_STOP);drop(&g,&f);
}
static void failures(void) {
    unsigned cases=0;
    for(unsigned kind=1;kind<=8;++kind) {
        model m=initial();lie_flow *f=flow();lie_generator *g=create(&m,f,options());assert(lie_flow_request(f,1)==LIE_FLOW_OK);
        if(kind<=5)m.fault=kind;else m.bad=kind-5;
        if(kind==1) { step(g);assert(state(g).active); }
        for(unsigned i=0;i<128 && !m.retired;++i)step(g);
        assert(m.retired && state(g).phase==LIE_GENERATOR_DONE && state(g).finish==LIE_GENERATOR_ERROR && !state(g).output_tokens);
        drop(&g,&f);++cases;
    }
    model m=initial();lie_flow *f=flow();lie_generator *g=create(&m,f,options());assert(lie_flow_request(f,1)==LIE_FLOW_OK);m.fault=2;step(g);m.fault=6;
    assert(lie_generator_advance(g,&error)==LIE_BACKEND_FAILED && state(g).phase==LIE_GENERATOR_RETAINED && state(g).reserved);
    assert(lie_generator_close(&g,&error)==LIE_INVALID);m.gate=0;step(g);assert(state(g).phase==LIE_GENERATOR_WAIT_DEVICE && state(g).reserved);
    lie_flow_event event;assert(lie_flow_next(f,&event)==LIE_FLOW_WOULD_BLOCK);m.gate=1;pump(g,LIE_GENERATOR_DONE);drop(&g,&f);++cases;
    m=initial();f=flow();g=create(&m,f,options());m.logits[1]=NAN;assert(lie_flow_request(f,1)==LIE_FLOW_OK);pump(g,LIE_GENERATOR_DONE);assert(!state(g).output_tokens && state(g).outcome==LIE_BACKEND_FAILED && m.retired);drop(&g,&f);++cases;
    printf("Generation failure/retirement boundaries: %u PASS (CPU SYNTHETIC EXECUTION)\n",cases);
}
static void validation(void) {
    model m=initial();lie_flow *f=flow();lie_generator_options o=options();lie_execution x=binding(&m);lie_generator *g=NULL;int32_t ids[]={2,3};
    o.keep_prefill_logits=2;assert(lie_generator_create(&x,ids,2,&o,f,&g,&error)==LIE_INVALID && !g);o=options();
    x.abi_version=1;assert(lie_generator_create(&x,ids,2,&o,f,&g,&error)==LIE_INVALID && !g);x.abi_version=LIE_EXECUTION_ABI;
    o.memory_budget_bytes=0;assert(lie_generator_create(&x,ids,2,&o,f,&g,&error)==LIE_RESOURCE_LIMIT && !g && !m.begins);o=options();
    for(unsigned i=1;i<=2;++i) { fail_allocation=i;assert(lie_generator_create(&x,ids,2,&o,f,&g,&error)==LIE_RESOURCE_LIMIT && !g && !fail_allocation); }
    ids[1]=4;assert(lie_generator_create(&x,ids,2,&o,f,&g,&error)==LIE_INVALID && !g);ids[1]=3;
    o.max_tokens=64;assert(lie_generator_create(&x,ids,2,&o,f,&g,&error)==LIE_INVALID && !g);o=options();
    m.state.position=1;assert(lie_generator_create(&x,ids,2,&o,f,&g,&error)==LIE_INVALID && !g);m.state.position=0;
    assert(lie_flow_cancel(f)==LIE_FLOW_OK && lie_flow_destroy(&f)==LIE_FLOW_OK);
    lie_flow_options small={1,1,4096};assert(lie_flow_create(&small,&f)==LIE_FLOW_OK);assert(lie_generator_create(&x,ids,2,&o,f,&g,&error)==LIE_INVALID && !g);
    assert(lie_flow_cancel(f)==LIE_FLOW_OK && lie_flow_destroy(&f)==LIE_FLOW_OK);
}
static void device_tokens(void) {
    for(unsigned kind=0;kind<5;++kind) {
        model m=initial();m.native=1;m.token=kind==1?-1:kind==2?4:1;m.bad=kind==3?2:0;
        lie_flow *f=flow();lie_generator_options o=options();lie_execution x=binding(&m);lie_generator *g=NULL;int32_t ids[]={2,3};
        if(kind==4) { m.native=2;assert(lie_generator_create(&x,ids,2,&o,f,&g,&error)==LIE_BACKEND_FAILED && !g && !m.begins);m.native=3;assert(lie_generator_create(&x,ids,2,&o,f,&g,&error)==LIE_BACKEND_FAILED && !g && !m.begins);assert(lie_flow_cancel(f)==LIE_FLOW_OK && lie_flow_destroy(&f)==LIE_FLOW_OK);continue; }
        ok(lie_generator_create(&x,ids,2,&o,f,&g,&error));assert(lie_flow_request(f,3)==LIE_FLOW_OK);
        if(kind) { pump(g,LIE_GENERATOR_DONE);assert(!state(g).output_tokens && state(g).outcome==LIE_BACKEND_FAILED && m.retired); }
        else for(unsigned n=0;n<3;++n) { step(g);pump(g,n==2?LIE_GENERATOR_DONE:LIE_GENERATOR_WAIT_CREDIT);lie_flow_event event;assert(lie_flow_next(f,&event)==LIE_FLOW_OK && event.tokens==1);lie_generator_token t;memcpy(&t,event.data,sizeof(t));assert(t.token==1 && t.ordinal==n);assert(lie_flow_release(f,event.ticket)==LIE_FLOW_OK); }
        drop(&g,&f);
    }
    puts("Execution token loans: explicit configuration, credit/commit, invalid-token/shape refusal and retirement PASS (CPU SYNTHETIC ONLY)");
}
static void asynchronous_acceptance(void) {
    for(unsigned cancel_commit=0;cancel_commit<2;++cancel_commit) {
        model m=initial();lie_flow *f=flow();lie_generator_options o=options();o.max_tokens=2;
        lie_execution x=binding(&m);lie_generator *g=NULL;int32_t ids[]={2,3};
        ok(lie_generator_create(&x,ids,2,&o,f,&g,&error));assert(lie_flow_request(f,2)==LIE_FLOW_OK);
        for(unsigned n=0;n<128 && !state(g).output_tokens;++n)step(g);
        assert(state(g).output_tokens==1 && state(g).position==2);
        lie_flow_event event;assert(lie_flow_next(f,&event)==LIE_FLOW_OK && event.tokens==1);assert(lie_flow_release(f,event.ticket)==LIE_FLOW_OK);
        m.async=1;
        for(unsigned n=0;n<128 && !m.committing;++n)step(g);
        assert(m.committing && state(g).active && state(g).reserved && state(g).position==2 && state(g).output_tokens==1);
        unsigned resolves=m.resolves,begins=m.begins;lie_flow_state fs;
        for(unsigned n=0;n<8;++n){step(g);assert(lie_flow_snapshot(f,&fs)==LIE_FLOW_OK && !fs.queued && fs.in_flight==1);assert(m.resolves==resolves && m.begins==begins && state(g).position==2 && state(g).output_tokens==1);}
        if(cancel_commit)assert(lie_flow_cancel(f)==LIE_FLOW_OK);
        m.gate=1;pump(g,LIE_GENERATOR_DONE);
        assert(m.state.position==3 && state(g).position==3 && state(g).decode_windows==1 && m.resolves==resolves);
        if(cancel_commit)assert(state(g).outcome==LIE_CANCELLED && state(g).output_tokens==1 && !m.retired);
        else {assert(state(g).output_tokens==2);assert(lie_flow_next(f,&event)==LIE_FLOW_OK && event.tokens==1);assert(lie_flow_release(f,event.ticket)==LIE_FLOW_OK);}
        drop(&g,&f);
    }
}
static void request_admission(void) {
    for(unsigned mode=0;mode<4;++mode) {
        model m=initial();lie_flow *f=flow();m.flow=f;lie_execution x=binding(&m);
        lie_execution_admission a={1,sizeof(a),&m,prepare};lie_generator_options o=options();int32_t ids[]={2,3,2,3,2,3,2};lie_generator *g=NULL;
        lie_execution_admission bad=a;bad.context=&a;unsigned before=allocations;
        assert(lie_generator_create_admitted(&x,NULL,&bad,ids,7,&o,f,&g,&error)==LIE_INVALID && !g && allocations==before && !m.prepares);
        ok(lie_generator_create_admitted(&x,NULL,&a,ids,7,&o,f,&g,&error));assert(!m.prepares);
        step(g);assert(!m.prepares && state(g).phase==LIE_GENERATOR_WAIT_CREDIT);
        if(mode==1)assert(lie_flow_cancel(f)==LIE_FLOW_OK);
        else { if(mode==2)m.fault=7;if(mode==3)m.cancel_prepare=1;assert(lie_flow_request(f,3)==LIE_FLOW_OK); }
        for(unsigned i=0;i<256 && state(g).phase!=LIE_GENERATOR_DONE;++i) {
            step(g);
            if(mode==0) { lie_flow_event event;if(lie_flow_next(f,&event)==LIE_FLOW_OK && event.end==LIE_FLOW_ACTIVE)assert(lie_flow_release(f,event.ticket)==LIE_FLOW_OK); }
        }
        assert(state(g).phase==LIE_GENERATOR_DONE);
        if(mode==0)assert(m.prepares==1 && m.prompt_length==7 && m.output_limit==3 && m.begins==5 && !m.retired && state(g).outcome==LIE_OK);
        else if(mode==1)assert(!m.prepares && !m.begins && !m.retired && state(g).outcome==LIE_CANCELLED);
        else if(mode==2)assert(m.prepares==1 && !m.begins && m.retired==1 && state(g).outcome==LIE_BACKEND_FAILED);
        else assert(m.prepares==1 && !m.begins && m.retired==1 && state(g).outcome==LIE_CANCELLED);
        drop(&g,&f);
    }
    puts("Whole-request admission: preparation before dispatch gate, cancellation during preparation, once across chunks/decode, failed preparation retirement PASS (CPU SYNTHETIC ONLY)");
}
int main(void) { request_admission();asynchronous_acceptance();device_tokens();validation();for(unsigned keep=0;keep<2;++keep) { success(0,0,keep);success(1,0,keep);success(0,1,keep); }stop_after_output();cancellations();failures();puts("Shared AR generation: chunked input, demand, borrowed-output pressure, cancellation, stop/length, stateless sampling and accepted/published frontiers PASS (CPU SYNTHETIC EXECUTION ONLY)");return 0; }
