/* SPDX-License-Identifier: MIT */
/* Real C17 owner with synthetic retained handles. No GPU/model inference. */
#include "lie/core.h"
#include "fake_executor.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static void tick(void) { struct timespec t={0,1000000}; nanosleep(&t,NULL); }
static lie_core_info wait_state(lie_core *core, lie_core_state state) {
  lie_core_info info = {0};
  for (unsigned i=0; i<5000; ++i) {
    lie_core_snapshot(core,&info);
    if (info.state==state) return info;
    tick();
  }
  assert(!"core state deadline"); return info;
}
static lie_core_retirement_info snapshot(lie_core *core) {
  lie_core_retirement_info out; lie_core_retirement_info_init(&out);
  assert(lie_core_retirement_snapshot(core,&out,NULL)==LIE_OK); return out;
}
static lie_core_retirement_info blocked(lie_core *core, uint64_t attempts) {
  for (unsigned i=0; i<5000; ++i) {
    lie_core_retirement_info out=snapshot(core);
    if (out.blocked && out.attempts==attempts) {
      lie_core_info info;lie_core_snapshot(core,&info);
      assert(info.state==LIE_FAILED && info.error[0]); return out;
    }
    tick();
  }
  assert(!"retirement deadline");return (lie_core_retirement_info){0};
}
static lie_core *start(unsigned width, bool live) {
  fake_calls_reset();fake_live_sessions(live);
  lie_core_options options;lie_core_options_init(&options);
  options.model_path=":fixture:";options.context=128;options.chunk=4;
  options.max_active=width;options.cache_policy.enabled=false;
  /* A zero retention budget deliberately forbids idle live KV sessions.
   * Resident-close fault cases need an explicit live budget; snapshot policy
   * remains disabled. Keep the nonresident close cases completely cache-off. */
  options.live_session_cache=live;
  options.prefix_cache_bytes=0;
  lie_core *core=lie_core_create(&options);assert(core);
  wait_state(core,LIE_READY);assert(!snapshot(core).blocked);return core;
}
static lie_job *submit_budget(lie_core *core, int32_t token, unsigned budget) {
  lie_core_request request;lie_core_request_init(&request);
  int32_t tokens[2]={token,10};
  request.kind=LIE_INPUT_TOKENS;request.tokens=tokens;request.token_count=2;
  request.max_tokens=budget;
  lie_job *job=NULL;assert(!lie_core_submit(core,&request,&job));return job;
}
static lie_job *submit(lie_core *core, int32_t token) {
  return submit_budget(core,token,1);
}
static lie_job_info consume(lie_job *job, bool success) {
  lie_flow *flow=lie_job_flow(job);assert(lie_flow_request(flow,1024)==LIE_FLOW_OK);
  for(unsigned i=0;i<5000;++i) {
    lie_flow_event event;lie_flow_status status=lie_flow_next(flow,&event);
    if(status==LIE_FLOW_WOULD_BLOCK){tick();continue;}
    assert(status==LIE_FLOW_OK);
    if(event.end!=LIE_FLOW_ACTIVE) {
      assert((event.end==LIE_FLOW_COMPLETE)==success);
      lie_job_info info;lie_job_snapshot(job,&info);assert(info.retired);return info;
    }
    assert(lie_flow_release(flow,event.ticket)==LIE_FLOW_OK);
  }
  assert(!"terminal deadline");return (lie_job_info){0};
}
static void finish(lie_core *core, const char *original) {
  lie_core_info info=wait_state(core,LIE_STOPPED);
  assert(strstr(info.error,original));
  lie_core_retirement_info out=snapshot(core);
  assert(!out.blocked && !out.retained_sequences && !out.model_retained);
  assert(lie_core_retirement_retry(core,NULL)==LIE_INVALID);
  lie_core_destroy(core);fake_live_sessions(false);
}
static void no_implicit_retry(lie_core *core, unsigned closes, uint64_t attempts) {
  /* Wake/stop is not permission to retry a permanent release fault. */
  lie_core_stop(core);
  for(unsigned i=0;i<20;++i)tick();
  assert(fake_calls_snapshot().close==closes);
  assert(snapshot(core).attempts==attempts && snapshot(core).blocked);
}
static void job_failure(bool configure, bool partial_create, bool false_success) {
  lie_core *core=start(1,false);
  fake_retained_sequence_close(false_success?1:2,false_success);
  fake_configure_fault(configure);fake_partial_sequence_create(partial_create);
  lie_job *job=submit(core,0);lie_job_info info=consume(job,false);
  const char *original=false_success?"sequence close succeeded with a retained handle":
      partial_create?"synthetic_partial_sequence_create_failure":
      configure?"synthetic_configuration_refusal":"synthetic_retained_sequence_close_failure";
  assert(strstr(info.error,original));
  assert(snapshot(core).retained_sequences==1 && !snapshot(core).blocked);
  assert(fake_calls_snapshot().close==1 && !fake_calls_snapshot().model_close);
  lie_job_release(job);lie_core_stop(core);
  if(!false_success) {
    lie_core_retirement_info out=blocked(core,1);
    assert(out.retained_sequences==1 && out.model_retained);
    assert(fake_calls_snapshot().create==1 && !fake_calls_snapshot().model_close);
    no_implicit_retry(core,2,1);
    assert(lie_core_retirement_retry(core,NULL)==LIE_OK);
  }
  finish(core,original);
}
static void resident_failure(bool eviction) {
  lie_core *core=start(1,true);
  lie_job *old=submit(core,0);consume(old,true);
  assert(!fake_calls_snapshot().close);
  fake_retained_sequence_close(2,false);
  if(eviction) {
    lie_job *next=submit(core,1);lie_job_info failed=consume(next,false);
    assert(strstr(failed.error,"synthetic_retained_sequence_close_failure"));
    assert(fake_calls_snapshot().create==1);lie_job_release(next);
  }
  lie_job_info prior;lie_job_snapshot(old,&prior);
  assert(prior.finish==LIE_FINISH_LENGTH && prior.output_tokens==1);
  lie_job_release(old);lie_core_stop(core);
  lie_core_retirement_info out=blocked(core,1);
  assert(out.retained_sequences==1 && !fake_calls_snapshot().model_close);
  assert(lie_core_retirement_retry(core,NULL)==LIE_OK);
  if(!eviction) {
    blocked(core,2);
    no_implicit_retry(core,2,2);
    assert(lie_core_retirement_retry(core,NULL)==LIE_OK);
  }
  finish(core,"synthetic_retained_sequence_close_failure");
  assert(fake_calls_snapshot().close==3 && fake_calls_snapshot().model_close==1);
}
static void model_failure(bool false_success) {
  lie_core *core=start(1,false);
  fake_retained_model_close(false_success?1:2,false_success);
  lie_core_stop(core);lie_core_retirement_info out=blocked(core,1);
  assert(!out.retained_sequences && out.model_retained);
  if(!false_success) {
    fake_barrier_arm_phase(FAKE_MODEL_CLOSE);
    assert(lie_core_retirement_retry(core,NULL)==LIE_OK);fake_barrier_wait();
    assert(!snapshot(core).blocked);
    assert(lie_core_retirement_retry(core,NULL)==LIE_INVALID);
    fake_barrier_release();blocked(core,2);
  }
  assert(lie_core_retirement_retry(core,NULL)==LIE_OK);
  finish(core,false_success?"model close succeeded with a retained handle":
              "synthetic_retained_model_close_failure");
}
static void partial_model_admission(void) {
  fake_calls_reset();fake_retained_model_close(1,false);
  lie_core_options options;lie_core_options_init(&options);
  options.model_path=":fixture-model-partial-open:";options.context=128;
  options.chunk=4;options.max_active=1;
  lie_core *core=lie_core_create(&options);assert(core);
  wait_state(core,LIE_FAILED);lie_core_stop(core);
  lie_core_retirement_info out=blocked(core,1);
  assert(out.model_retained&&!out.retained_sequences);
  fake_calls calls=fake_calls_snapshot();assert(!calls.create&&!calls.prefill&&!calls.decode);
  assert(lie_core_retirement_retry(core,NULL)==LIE_OK);
  finish(core,"synthetic_partial_model_open");
  assert(fake_calls_snapshot().model_close==2);
}
static void full_reservation(void) {
  lie_core *core=start(LIE_DECODE_MAX_ROWS,false);
  lie_job *jobs[LIE_DECODE_MAX_ROWS];
  for(unsigned i=0;i<LIE_DECODE_MAX_ROWS;++i)jobs[i]=submit_budget(core,0,32);
  bool ready=false;
  for(unsigned i=0;i<5000;++i) {
    lie_core_info info;lie_core_snapshot(core,&info);
    if(info.active==LIE_DECODE_MAX_ROWS &&
       fake_calls_snapshot().prefill==LIE_DECODE_MAX_ROWS){ready=true;break;}
    tick();
  }
  if(!ready) {
    lie_core_info info;lie_core_snapshot(core,&info);fake_calls calls=fake_calls_snapshot();
    fprintf(stderr,"reservation fixture: state=%d active=%u queued=%u prefill=%u create=%u error=%s\n",
        info.state,info.active,info.queued,calls.prefill,calls.create,info.error);
  }
  assert(ready);
  fake_retained_sequence_close(2*LIE_DECODE_MAX_ROWS,false);
  lie_core_stop(core);lie_core_retirement_info out=blocked(core,1);
  assert(out.retained_sequences==LIE_DECODE_MAX_ROWS);
  assert(fake_calls_snapshot().close==2*LIE_DECODE_MAX_ROWS);
  assert(!fake_calls_snapshot().model_close);
  for(unsigned i=0;i<LIE_DECODE_MAX_ROWS;++i)lie_job_release(jobs[i]);
  assert(lie_core_retirement_retry(core,NULL)==LIE_OK);
  finish(core,"synthetic_retained_sequence_close_failure");
  assert(fake_calls_snapshot().close==3*LIE_DECODE_MAX_ROWS);
}
static void snapshot_contract(void) {
  lie_core *core=start(1,false);
  lie_core_retirement_info out;memset(&out,0xa5,sizeof(out));
  lie_core_retirement_info before=out;lie_error error={0};
  assert(lie_core_retirement_snapshot(core,&out,&error)==LIE_INVALID);
  assert(!memcmp(&before,&out,sizeof(out)) && error.message[0]);
  assert(lie_core_retirement_snapshot(NULL,&out,NULL)==LIE_INVALID);
  assert(lie_core_retirement_retry(NULL,NULL)==LIE_INVALID);
  assert(lie_core_retirement_retry(core,NULL)==LIE_INVALID);
  lie_core_stop(core);wait_state(core,LIE_STOPPED);lie_core_destroy(core);
}
int main(void) {
  snapshot_contract();job_failure(false,false,false);
  job_failure(true,false,false);job_failure(false,true,false);
  job_failure(false,false,true);resident_failure(false);resident_failure(true);
  model_failure(false);model_failure(true);partial_model_admission();full_reservation();
  puts("core retained retirement: PASS (synthetic, no inference)");return 0;
}
