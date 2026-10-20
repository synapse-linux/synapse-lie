/* SPDX-License-Identifier: MIT */
/* Synthetic lifetime/identity fixtures. NOT-INFERENCE. */
#include "lie/core_checkpoint.h"
#include <assert.h>
#include <string.h>
#include <time.h>

static void tick(void) { struct timespec t={0,1000000}; nanosleep(&t,NULL); }
static void wait_core(lie_core *c, lie_core_state state) {
    lie_core_info i={0};
    for(unsigned k=0;k<10000;++k) {
        lie_core_snapshot(c,&i);
        if(i.state==state)return;
        tick();
    }
    assert(!"core deadline");
}
static lie_core *start(void) {
    lie_core_options o; lie_core_options_init(&o);
    o.model_path=":fixture:";o.context=512;o.chunk=64;
    o.prefix_cache_bytes=0;
    lie_core *c=lie_core_create(&o);assert(c);wait_core(c,LIE_READY);return c;
}
static void stop(lie_core *c) {
    lie_core_stop(c);wait_core(c,LIE_STOPPED);lie_core_destroy(c);
}
static lie_job_info consume(lie_job *j, lie_job_finish expected, int32_t output[16]) {
    lie_flow *f=lie_job_flow(j);assert(lie_flow_request(f,128)==LIE_FLOW_OK);
    bool terminal=false;
    for(unsigned k=0;k<10000&&!terminal;++k) {
        lie_flow_event event;
        lie_flow_status rc=lie_flow_next(f,&event);
        if(rc==LIE_FLOW_WOULD_BLOCK){tick();continue;}
        assert(rc==LIE_FLOW_OK);
        terminal=event.end!=LIE_FLOW_ACTIVE;
        if(!terminal)assert(lie_flow_release(f,event.ticket)==LIE_FLOW_OK);
    }
    assert(terminal);
    lie_job_info info={0};
    for(unsigned k=0;k<10000;++k){lie_job_snapshot(j,&info);if(info.retired)break;tick();}
    assert(info.retired&&info.finish==expected);
    if(expected==LIE_FINISH_LENGTH){
        size_t n=0;assert(lie_job_output_tokens(j,output,16,&n)==LIE_OK&&n==16);
    }
    return info;
}
static lie_core_request request(const int32_t *tokens,size_t n) {
    lie_core_request r;lie_core_request_init(&r);
    r.kind=LIE_INPUT_TOKENS;r.tokens=tokens;r.token_count=n;
    r.max_tokens=16;r.eos_policy=LIE_EOS_IGNORE;return r;
}
static void continuation(uint64_t limit) {
    int32_t tokens[256],actual[16],expected[16];
    for(unsigned i=0;i<256;++i)tokens[i]=(int32_t)(i%200);
    lie_core *c=start();
    lie_core_request r=request(tokens,128);
    lie_core_checkpoint_options options={.capture_prompt=true,.max_payload_bytes=limit};
    lie_job *j=NULL;
    assert(lie_core_submit_checkpoint(c,&r,&options,&j)==0);
    consume(j,LIE_FINISH_LENGTH,actual);
    lie_core_checkpoint *p=NULL;
    assert(lie_job_prompt_checkpoint(j,&p,NULL)==LIE_OK);
    assert(lie_core_checkpoint_tokens(p)==128);
    assert((lie_core_checkpoint_payload_bytes(p)>0)==(limit>0));
    lie_job_release(j);j=NULL;

    /* The caller's reference may be dropped immediately after admission. */
    r=request(tokens,256);options.resume=p;options.capture_prompt=false;
    assert(lie_core_submit_checkpoint(c,&r,&options,&j)==0);
    lie_core_checkpoint_release(&p);
    lie_job_info hot=consume(j,LIE_FINISH_LENGTH,actual);
    assert(hot.prefill_tokens==128&&hot.output_tokens==16);
    assert(hot.cached_tokens==(limit?128u:0u));
    assert(hot.checkpoint_replayed_tokens==(limit?0u:128u));
    assert(hot.checkpoint_replay_calls==(limit?0u:2u));
    assert(!hot.checkpoint_payload_bytes);
    lie_job_release(j);j=NULL;
    assert(lie_core_submit(c,&r,&j)==0);
    consume(j,LIE_FINISH_LENGTH,expected);
    assert(!memcmp(actual,expected,sizeof(actual)));
    lie_job_release(j);stop(c);
}
static void identities_and_lifetime(uint64_t limit) {
    int32_t tokens[256]={0},out[16];lie_job *j=NULL;
    lie_core *a=start(),*b=start();
    lie_core_request r=request(tokens,128);
    lie_core_checkpoint_options options={.capture_prompt=true,
        .max_payload_bytes=limit};
    assert(lie_core_submit_checkpoint(a,&r,&options,&j)==0);
    consume(j,LIE_FINISH_LENGTH,out);
    lie_core_checkpoint *p=NULL,*other=NULL;
    assert(lie_job_prompt_checkpoint(j,&p,NULL)==LIE_OK);
    assert(lie_job_prompt_checkpoint(j,&other,NULL)==LIE_OK);
    lie_job_release(j);j=NULL;
    options.resume=p;options.capture_prompt=false;r=request(tokens,256);
    /* A matching token list cannot authorize state from another model open. */
    assert(lie_core_submit_checkpoint(b,&r,&options,&j)==0);
    consume(j,LIE_FINISH_INVALID,out);lie_job_release(j);j=NULL;
    wait_core(b,LIE_READY);
    /* A physical mismatch is refused even with the same model lifetime. */
    tokens[0]=1;
    assert(lie_core_submit_checkpoint(a,&r,&options,&j)==0);
    consume(j,LIE_FINISH_INVALID,out);lie_job_release(j);j=NULL;
    wait_core(a,LIE_READY);tokens[0]=0;
    /* Refusal did not mutate or consume the immutable checkpoint. */
    assert(lie_core_submit_checkpoint(a,&r,&options,&j)==0);
    consume(j,LIE_FINISH_LENGTH,out);lie_job_release(j);j=NULL;
    /* Protocol metadata cannot be smuggled into the temporary raw-ID path. */
    r.kind=LIE_INPUT_TEXT;r.text="not raw IDs";r.text_bytes=11;
    assert(lie_core_submit_checkpoint(a,&r,&options,&j)==3&&!j);
    stop(a);stop(b);
    assert(lie_core_checkpoint_tokens(p)==128);
    lie_core_checkpoint_release(&p);lie_core_checkpoint_release(&other);
    lie_core_checkpoint_release(&other);
}
int main(void) {
    continuation(0);
    continuation(LIE_CORE_CHECKPOINT_DEFAULT_LIMIT);
    identities_and_lifetime(0);
    identities_and_lifetime(LIE_CORE_CHECKPOINT_DEFAULT_LIMIT);
    return 0;
}
