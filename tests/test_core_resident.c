/* SPDX-License-Identifier: MIT */
/* Synthetic owner/state fixtures. No GPU or model-performance claims. */
#include "lie/core.h"
#include "fake_executor.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static void tick(void) { struct timespec t={0,1000000}; nanosleep(&t,NULL); }
static lie_core_info wait_state(lie_core *c, lie_core_state state) {
  lie_core_info i={0};
  for(unsigned k=0;k<5000;++k) {
    lie_core_snapshot(c,&i); if(i.state==state)return i; tick();
  }
  assert(!"owner deadline"); return i;
}
static lie_core *start(unsigned slots, bool cache) {
  fake_calls_reset(); fake_live_sessions(true);
  lie_core_options o; lie_core_options_init(&o);
  o.model_path=":fixture:"; o.context=512; o.chunk=16; o.max_active=slots;
  o.prefix_cache_bytes=1024*1024;
  /* These cases isolate resident reuse from optional snapshot capture. */
  o.cache_policy.enabled=true; o.cache_policy.min_tokens=1;
  if(!cache){o.cache_policy.cold_max_tokens=0;o.cache_policy.capture_finish=false;}
  o.cache_policy.boundary_trim_tokens=o.cache_policy.boundary_align_tokens=0;
  o.cache_policy.continued_interval_tokens=0;
  lie_core *c=lie_core_create(&o); assert(c); wait_state(c,LIE_READY); return c;
}
static lie_job *submit(lie_core *c,const int32_t *tokens,size_t count) {
  lie_core_request r;lie_core_request_init(&r);
  r.kind=LIE_INPUT_TOKENS;r.tokens=tokens;r.token_count=count;r.max_tokens=2;
  lie_job *j=NULL;assert(lie_core_submit(c,&r,&j)==0);return j;
}
static lie_job_info consume(lie_job *j,bool success) {
  lie_flow *f=lie_job_flow(j); assert(lie_flow_request(f,256)==LIE_FLOW_OK);
  for(unsigned k=0;k<10000;++k) {
    lie_flow_event e;lie_flow_status s=lie_flow_next(f,&e);
    if(s==LIE_FLOW_WOULD_BLOCK){tick();continue;}
    assert(s==LIE_FLOW_OK);
    if(e.end!=LIE_FLOW_ACTIVE) {
      assert((e.end==LIE_FLOW_COMPLETE)==success);
      lie_job_info i;lie_job_snapshot(j,&i);assert(i.retired);return i;
    }
    assert(lie_flow_release(f,e.ticket)==LIE_FLOW_OK);
  }
  assert(!"output deadline");return (lie_job_info){0};
}
static void stop(lie_core *c,bool fault) {
  lie_core_stop(c);lie_core_info i=wait_state(c,LIE_STOPPED);
  assert((i.error[0]!=0)==fault);lie_core_destroy(c);fake_live_sessions(false);
}
static void single_slot(void) {
  lie_core *c=start(1,false);
  int32_t a[]={0,10,10,10}, continuation[]={0,10,10,10,0,1,10,10};
  lie_job *old=submit(c,a,4);lie_job_info first=consume(old,true);
  assert(!first.cached_tokens&&first.prefill_tokens==4);
  fake_calls before=fake_calls_snapshot();assert(before.create==1&&!before.close);
  fake_barrier_arm_phase(FAKE_DECODE);
  lie_job *next=submit(c,continuation,8);
  assert(lie_flow_request(lie_job_flow(next),256)==LIE_FLOW_OK);
  fake_barrier_wait();
  /* A retired consumer still owns its witnesses; its cancellation cannot
   * latch the sequence now attached to another request. */
  lie_job_cancel(old);fake_barrier_release();
  lie_job_info hot=consume(next,true);
  assert(hot.cached_tokens==6&&hot.live_cached_tokens==6);
  assert(hot.prefill_tokens==2&&hot.prefill_calls==1&&hot.output_tokens==2);
  lie_job_info original;lie_job_snapshot(old,&original);
  assert(original.output_tokens==2&&original.prompt_tokens==4);
  lie_job_release(old);lie_job_release(next);
  assert(fake_calls_snapshot().create==1&&!fake_calls_snapshot().close);
  stop(c,false);assert(fake_calls_snapshot().close==1);
}
static void alternating(void) {
  lie_core *c=start(1,true);
  int32_t a[]={0,10,10,10}, b[]={1,10,10,10};
  int32_t a2[]={0,10,10,10,0,1,10,10};
  lie_job *j=submit(c,a,4);consume(j,true);lie_job_release(j);
  j=submit(c,b,4);lie_job_info other=consume(j,true);lie_job_release(j);
  assert(!other.live_cached_tokens&&!other.cached_tokens);
  j=submit(c,a2,8);lie_job_info back=consume(j,true);lie_job_release(j);
  assert(!back.live_cached_tokens&&back.cached_tokens==6&&back.prefill_tokens==2);
  assert(fake_calls_snapshot().create==3&&fake_calls_snapshot().close==2);
  stop(c,false);assert(fake_calls_snapshot().close==3);
}
static void two_slots(void) {
  lie_core *c=start(2,false);
  int32_t a[]={0,10,10,10},b[]={1,10,10,10};
  int32_t a2[]={0,10,10,10,0,1,10,10};
  lie_job *j=submit(c,a,4);consume(j,true);lie_job_release(j);
  j=submit(c,b,4);consume(j,true);lie_job_release(j);
  assert(fake_calls_snapshot().create==2&&!fake_calls_snapshot().close);
  j=submit(c,a2,8);lie_job_info i=consume(j,true);lie_job_release(j);
  assert(i.live_cached_tokens==6&&i.prefill_tokens==2);
  assert(fake_calls_snapshot().create==2&&!fake_calls_snapshot().close);
  stop(c,false);assert(fake_calls_snapshot().close==2);
}
static void text_boundary(void) {
  lie_core *c=start(1,false);fake_tokenizer_merge(false);
  lie_core_request r;lie_core_request_init(&r);
  r.kind=LIE_INPUT_TEXT;r.text="ab";r.text_bytes=2;r.max_tokens=1;
  lie_job *j=NULL;assert(!lie_core_submit(c,&r,&j));
  lie_job_info a=consume(j,true);lie_job_release(j);assert(a.prompt_tokens==2);
  /* The fixture output is token1000 = 256 bytes of 'Z'. The next tokenizer
   * merges 'ab', so exact token matching cannot reuse the old physical IDs. */
  char text[260];text[0]='a';text[1]='b';memset(text+2,'Z',256);text[258]='!';
  r.text=text;r.text_bytes=259;fake_tokenizer_merge(true);j=NULL;
  assert(!lie_core_submit(c,&r,&j));lie_job_info b=consume(j,true);
  int32_t ids[260];size_t count=0;
  assert(lie_job_prompt_tokens(j,ids,260,&count)==LIE_OK&&count==258);
  assert(ids[0]==500&&ids[257]==128+'!');
  for(size_t i=1;i<257;++i)assert(ids[i]==128+'Z');
  lie_job_release(j);
  assert(!b.live_cached_tokens&&b.prefill_tokens==258&&b.prompt_tokens==258);
  assert(fake_calls_snapshot().create==2);stop(c,false);fake_tokenizer_merge(false);
}
static void request_controls(void) {
  lie_core *c=start(1,false);int32_t a[]={0,10};
  lie_job *j=submit(c,a,2);consume(j,true);lie_job_release(j);
  int32_t a2[]={0,10,0,1,10};
  lie_core_request r;lie_core_request_init(&r);r.kind=LIE_INPUT_TOKENS;
  r.tokens=a2;r.token_count=5;r.max_tokens=2;
  lie_logit_bias bias={.token=7,.bias=100};
  r.generation.logit_bias=&bias;r.generation.logit_bias_count=1;
  r.eos_policy=LIE_EOS_IGNORE;j=NULL;
  assert(!lie_core_submit(c,&r,&j));lie_job_info b=consume(j,true);lie_job_release(j);
  assert(b.live_cached_tokens==4&&b.prefill_tokens==1);
  int32_t a3[]={0,10,0,1,10,7,7,10};
  j=submit(c,a3,8);lie_job_info d=consume(j,true);lie_job_release(j);
  assert(d.live_cached_tokens==7&&d.prefill_tokens==1);
  int32_t a4[]={0,10,0,1,10,7,7,10,0,1,10};
  j=submit(c,a4,11);lie_job_info e=consume(j,true);lie_job_release(j);
  assert(e.live_cached_tokens==10);stop(c,false);
}
static void eviction_failure(void) {
  lie_core *c=start(1,false);int32_t a[]={0,10},b[]={1,10};
  lie_job *j=submit(c,a,2);consume(j,true);lie_job_release(j);
  fake_close_fault(true);j=submit(c,b,2);lie_job_info i=consume(j,false);
  assert(i.finish==LIE_FINISH_BACKEND);
  assert(strstr(i.error,"synthetic_sequence_close_failure"));lie_job_release(j);
  wait_state(c,LIE_FAILED);stop(c,true);
}
static void shutdown_failure(void) {
  lie_core *c=start(1,false);int32_t a[]={0,10};
  lie_job *j=submit(c,a,2);consume(j,true);lie_job_release(j);
  fake_close_fault(true);stop(c,true);
}
static void zero_snapshot_budget_keeps_live_reuse(void) {
  fake_calls_reset();fake_live_sessions(true);
  lie_core_options o;lie_core_options_init(&o);
  o.model_path=":fixture:";o.context=512;o.chunk=16;o.max_active=1;
  o.prefix_cache_bytes=0; /* Host snapshots off; device session stays live. */
  lie_core *c=lie_core_create(&o);assert(c);wait_state(c,LIE_READY);
  int32_t a[]={0,10,10,10}, continuation[]={0,10,10,10,0,1,10,10};
  lie_job *j=submit(c,a,4);lie_job_info first=consume(j,true);lie_job_release(j);
  assert(!first.cached_tokens&&!first.live_cached_tokens&&first.prefill_tokens==4);
  assert(fake_calls_snapshot().create==1&&!fake_calls_snapshot().close);
  j=submit(c,continuation,8);lie_job_info second=consume(j,true);lie_job_release(j);
  assert(second.cached_tokens==6&&second.live_cached_tokens==6&&!second.ssd_cached_tokens);
  assert(second.prefill_tokens==2&&second.prefill_calls==1);
  assert(fake_calls_snapshot().create==1&&!fake_calls_snapshot().close);
  stop(c,false);
}
static void explicit_live_cache_off_is_cold(void) {
  fake_calls_reset();fake_live_sessions(true);
  lie_core_options o;lie_core_options_init(&o);
  o.model_path=":fixture:";o.context=512;o.chunk=16;o.max_active=1;
  o.live_session_cache=false;o.prefix_cache_bytes=0;
  lie_core *c=lie_core_create(&o);assert(c);wait_state(c,LIE_READY);
  int32_t a[]={0,10,10,10}, continuation[]={0,10,10,10,0,1,10,10};
  lie_job *j=submit(c,a,4);consume(j,true);lie_job_release(j);
  assert(fake_calls_snapshot().create==1&&fake_calls_snapshot().close==1);
  j=submit(c,continuation,8);lie_job_info second=consume(j,true);lie_job_release(j);
  assert(!second.cached_tokens&&!second.live_cached_tokens&&!second.ssd_cached_tokens);
  assert(second.prefill_tokens==8&&second.prefill_calls==1);
  assert(fake_calls_snapshot().create==2&&fake_calls_snapshot().close==2);
  stop(c,false);
}
int main(void) {
  single_slot();alternating();two_slots();text_boundary();request_controls();
  eviction_failure();shutdown_failure();zero_snapshot_budget_keeps_live_reuse();
  explicit_live_cache_off_is_cold();
  puts("resident session owner: PASS (synthetic, no inference)");return 0;
}
