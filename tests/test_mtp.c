/* SPDX-License-Identifier: MIT */
/* Model-neutral reactive MTP contract. Synthetic providers, NOT-INFERENCE. */
#include "fake_executor.h"
#include "lie/core.h"
#include "lie/inference.h"
#include "lie/state.h"
#include "lie/store.h"
#ifdef TEST_VISION
#include "vision_fixture.h"
#include <stdlib.h>
#endif
#include <assert.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
static void pause_short(void) {
  struct timespec t = {0, 1000000};
  nanosleep(&t, NULL);
}
static lie_core_info ready(lie_core *c, lie_core_state target) {
  lie_core_info i = {0};
  for (unsigned n = 0; n < 5000; ++n) {
    lie_core_snapshot(c, &i);
    if (i.state == target)
      return i;
    pause_short();
  }
  fprintf(stderr, "Core state %d, expected %d: %s\n", i.state, target,
          i.error);
  assert(!"core deadline");
  return i;
}
static lie_flow_event next(lie_job *j) {
  lie_flow_event e = {0};
  for (unsigned n = 0; n < 5000; ++n) {
    lie_flow_status s = lie_flow_next(lie_job_flow(j), &e);
    if (s == LIE_FLOW_OK)
      return e;
    assert(s == LIE_FLOW_WOULD_BLOCK);
    struct pollfd fd = {lie_flow_fd(lie_job_flow(j), LIE_FLOW_OUTPUT_READY),
                        POLLIN, 0};
    assert(poll(&fd, 1, 1) >= 0);
    lie_flow_drain(lie_job_flow(j), LIE_FLOW_OUTPUT_READY);
  }
  assert(!"flow deadline");
  return e;
}
static void family(const char *predictor, unsigned burst) {
  lie_core_options o;
  lie_core_options_init(&o);
  o.model_path = ":fixture:";
  o.mtp_model_path = predictor;
#ifdef TEST_VISION
  o.vision_model_path = burst==13?":vision-b:":":vision-a:";
#endif
  o.context = 128;
  o.chunk = 4;
  o.max_active = 2;
  lie_core *c = lie_core_create(&o);
  assert(c);
  lie_core_info ci = ready(c, LIE_READY);
  assert(ci.model.speculative_supported && ci.mtp.max_output_tokens == burst && ci.mtp.prefix_state_supported);
  int32_t tokens[] = {1, 10, 10, 10};
  lie_core_request r;
  lie_core_request_init(&r);
  r.kind = LIE_INPUT_TOKENS;
  r.tokens = tokens;
  r.token_count = 4;
  r.max_tokens = 19;
#ifdef TEST_VISION
  unsigned char *pixels=NULL;size_t bytes=0;lie_image_format format;
  assert(lie_image_data_url(image_url,strlen(image_url),&pixels,&bytes,&format,NULL)==LIE_OK);
  lie_image_input image={pixels,bytes,format,0,2};lie_chat_message message={LIE_CHAT_USER,"LONG",4};
  r.kind=LIE_INPUT_MESSAGES;r.tokens=NULL;r.token_count=0;r.chat.messages=&message;r.chat.count=1;r.images=&image;r.image_count=1;
#endif
  lie_job *a = NULL, *b = NULL;
  fake_barrier_arm_phase(FAKE_PREFILL);
  assert(!lie_core_submit(c, &r, &a));
  fake_barrier_wait();
  assert(!lie_core_submit(c, &r, &b));
  assert(lie_flow_request(lie_job_flow(a), 64) == LIE_FLOW_OK);
  assert(lie_flow_request(lie_job_flow(b), 64) == LIE_FLOW_OK);
  fake_barrier_release();
#ifdef TEST_VISION
  free(pixels);
#endif
  lie_job *jobs[] = {a, b};
  for (unsigned i = 0; i < 2; ++i) {
    unsigned total = 0, maximum = 0;
    for (;;) {
      lie_flow_event e = next(jobs[i]);
      if (e.end != LIE_FLOW_ACTIVE) {
        assert(e.end == LIE_FLOW_COMPLETE);
        break;
      }
      assert(e.token_offset == total && e.tokens && e.tokens <= burst &&
             e.bytes == e.tokens * 256);
      if (e.tokens > maximum)
        maximum = (unsigned)e.tokens;
      total += (unsigned)e.tokens;
      assert(lie_flow_release(lie_job_flow(jobs[i]), e.ticket) == LIE_FLOW_OK);
    }
    assert(total == 19 && maximum == burst);
    lie_job_info info;
    lie_job_snapshot(jobs[i], &info);
    assert(info.output_tokens == 19 &&
           info.decode_calls == (19 + burst - 1) / burst &&
           info.mtp_accepted > 0 && info.mtp_accepted == info.mtp_drafted);
    int32_t output[19];
    size_t n = 0;
    assert(lie_job_output_tokens(jobs[i], output, 19, &n) == LIE_OK && n == 19);
    for (unsigned k = 0; k < 19; ++k)
      assert(output[k] == 1000);
    lie_job_release(jobs[i]);
  }
  lie_core_stop(c);
  ready(c, LIE_STOPPED);
  lie_core_destroy(c);
}
static void cache_state(const char *predictor) {
  lie_model_options o={LIE_EXECUTOR_ABI,sizeof(o),128,4,LIE_ROPE_NATIVE};lie_error e={0};
  lie_model *m=NULL;assert(lie_backend_open_mtp(":fixture:",&o,2,predictor,0,&m,&e)==LIE_OK);
  lie_sequence *source=NULL;assert(lie_sequence_create(m,&source,&e)==LIE_OK);
  int32_t tokens[]={1,10,10,10};assert(lie_sequence_prefill(source,tokens,4,&e)==LIE_OK);
  for(unsigned frontier=0;frontier<2;++frontier){
    if(frontier){lie_mtp_outcome result;uint32_t budget=3;
      assert(lie_sequences_decode_mtp(&source,&budget,1,&result,&e)==LIE_OK&&result.emitted==3);}
    lie_state_layout plan;uint64_t retained=0;assert(lie_state_plan(source,&plan,&retained,&e)==LIE_OK);
    lie_state *state=NULL;assert(lie_state_capture(source,&plan,retained-1,&state,&e)==LIE_RESOURCE_LIMIT&&!state);
    assert(lie_state_capture(source,&plan,retained,&state,&e)==LIE_OK);
    lie_sequence *a=NULL,*b=NULL;assert(lie_sequence_create(m,&a,&e)==LIE_OK&&lie_sequence_create(m,&b,&e)==LIE_OK);
    assert(lie_state_restore(a,state,&e)==LIE_OK&&lie_state_restore(b,state,&e)==LIE_OK);
    assert(lie_state_restore(a,state,&e)==LIE_INVALID); /* Destination must be pristine. */
    lie_sequence *rows[]={a,b};uint32_t budgets[]={3,3};lie_mtp_outcome results[2];
    assert(lie_sequences_decode_mtp(rows,budgets,2,results,&e)==LIE_OK);
    assert(results[0].emitted==3&&results[1].emitted==3&&results[0].position==plan.token_count+3);
    assert(!memcmp(results[0].tokens,results[1].tokens,3*sizeof(int32_t)));
    lie_state_destroy(&state);assert(lie_sequence_close(&a,&e)==LIE_OK&&lie_sequence_close(&b,&e)==LIE_OK);
  }
  assert(lie_sequence_close(&source,&e)==LIE_OK&&lie_model_close(&m,&e)==LIE_OK);
}
static void cache_identity(void) {
  lie_model_options o={LIE_EXECUTOR_ABI,sizeof(o),128,4,LIE_ROPE_NATIVE};
  const char *predictors[]={":fixture:",":wide-fixture:",":fixture:"};
  uint32_t drafts[]={2,2,3};lie_state_identity ids[3];
  for(unsigned i=0;i<3;++i){lie_model *m=NULL;uint64_t domain;
    assert(lie_backend_open_mtp(":fixture:",&o,2,predictors[i],drafts[i],&m,NULL)==LIE_OK);
    assert(lie_model_state_identity(m,&ids[i],&domain,NULL)==LIE_OK);
    assert(lie_model_close(&m,NULL)==LIE_OK);
    for(unsigned j=0;j<i;++j)assert(memcmp(&ids[i],&ids[j],sizeof(ids[i])));
  }
  lie_core_options opts;lie_core_options_init(&opts);opts.model_path=":fixture:";
  opts.mtp_model_path=":no-state-fixture:";opts.context=128;opts.chunk=4;
  opts.prefix_cache_bytes=UINT64_C(16)*1024u*1024u;
  lie_core *c=lie_core_create(&opts);assert(c);lie_core_info info=ready(c,LIE_FAILED);
  assert(strstr(info.error,"complete prefix-state support"));
  lie_core_stop(c);ready(c,LIE_STOPPED);lie_core_destroy(c);
  opts.prefix_cache_bytes=0;c=lie_core_create(&opts);assert(c);ready(c,LIE_READY);
  lie_core_stop(c);ready(c,LIE_STOPPED);lie_core_destroy(c);
#ifdef TEST_VISION
  const char *encoders[]={":vision-a:",":vision-b:",":vision-a:",":vision-a:"};
  const char *joint_predictors[]={":fixture:",":fixture:",":wide-fixture:",":fixture:"};
  uint32_t joint_drafts[]={2,2,2,3};lie_state_identity joint_ids[4];
  for(unsigned i=0;i<4;++i){lie_model *m=NULL;uint64_t domain;
    assert(lie_backend_open_mtp_vision(":fixture:",&o,2,joint_predictors[i],joint_drafts[i],encoders[i],&m,NULL)==LIE_OK);
    assert(lie_model_state_identity(m,&joint_ids[i],&domain,NULL)==LIE_OK);
    assert(lie_model_close(&m,NULL)==LIE_OK);
    for(unsigned j=0;j<i;++j)assert(memcmp(&joint_ids[i],&joint_ids[j],sizeof(joint_ids[i])));
  }
  opts.vision_model_path=":vision-a:";opts.prefix_cache_bytes=UINT64_C(16)*1024u*1024u;
  c=lie_core_create(&opts);assert(c);info=ready(c,LIE_FAILED);
  assert(strstr(info.error,"complete prefix-state support"));
  lie_core_stop(c);ready(c,LIE_STOPPED);lie_core_destroy(c);
  opts.mtp_model_path=":fixture:";opts.vision_model_path=":vision-no-state:";
  c=lie_core_create(&opts);assert(c);info=ready(c,LIE_FAILED);
  assert(strstr(info.error,"semantic prefix state"));
  lie_core_stop(c);ready(c,LIE_STOPPED);lie_core_destroy(c);
  opts.prefix_cache_bytes=0;c=lie_core_create(&opts);assert(c);ready(c,LIE_READY);
  lie_core_stop(c);ready(c,LIE_STOPPED);lie_core_destroy(c);
#endif
}
typedef struct {
  lie_sequence *s;
  lie_flow *f;
} cancel_arg;
static void *cancel_during(void *v) {
  cancel_arg *a = v;
  fake_barrier_wait();
  lie_sequence_cancel(a->s);
  lie_flow_cancel(a->f);
  fake_barrier_release();
  return NULL;
}
static void dispatch(void) {
  lie_error e = {0};
  lie_model *m = NULL;
  lie_model_options o = {LIE_EXECUTOR_ABI,sizeof(o), 128, 4,LIE_ROPE_NATIVE};
#ifdef TEST_VISION
  assert(lie_backend_open_mtp_vision(":fixture:",&o,2,":wide-fixture:",12,":vision-b:",&m,&e)==LIE_OK);
  unsigned char *pixels=NULL;size_t bytes=0;lie_image_format format;
  assert(lie_image_data_url(image_url,strlen(image_url),&pixels,&bytes,&format,&e)==LIE_OK);
  lie_image_input image={pixels,bytes,format,0,2};lie_chat_message message={LIE_CHAT_USER,"LONG",4};
  lie_chat_template chat={.messages=&message,.count=1};int32_t prepared[128];size_t prompt_count=0;lie_vision_prompt *vision=NULL;
  assert(lie_model_prepare_vision(m,&chat,&image,1,prepared,128,&prompt_count,&vision,&e)==LIE_OK);free(pixels);
#else
  assert(lie_backend_open_mtp(":fixture:", &o, 2, ":wide-fixture:", 12, &m,&e)==LIE_OK);
  size_t prompt_count=4;
#endif
  lie_sequence *s[2] = {0};
  lie_flow *f[2] = {0};
  lie_flow_options fo = {1, 4096, 32768};
  int32_t tokens[] = {1, 10, 10, 10};
  (void)tokens;
  lie_inference_row rows[2] = {0};
  lie_inference_batch batch;
  for (unsigned i = 0; i < 2; ++i) {
    assert(lie_sequence_create(m, &s[i], &e) == LIE_OK);
#ifdef TEST_VISION
    assert(lie_sequence_attach_vision(s[i],vision,&e)==LIE_OK);
    for(size_t n=4;n<prompt_count+4;n+=4){size_t at=n<prompt_count?n:prompt_count;
      assert(lie_sequence_prefill(s[i],prepared,at,&e)==LIE_OK);if(at==prompt_count)break;}
#else
    assert(lie_sequence_prefill(s[i], tokens, 4, &e) == LIE_OK);
#endif
    assert(lie_flow_create(&fo, &f[i]) == LIE_FLOW_OK);
    rows[i] = (lie_inference_row){.sequence = s[i],
                                  .flow = f[i],
                                  .position = (uint32_t)prompt_count,
                                  .context = 128,
                                  .vocab = 2048,
                                  .step_tokens = 13};
  }
  #ifdef TEST_VISION
  assert(lie_vision_prompt_close(&vision,&e)==LIE_OK);
  #endif
  fake_calls_reset();
  assert(lie_inference_prepare(rows, 2, 2, &batch, &e) == LIE_OK &&
         !batch.selected);
  assert(lie_inference_run(&batch, &e) == LIE_OK &&
         !fake_calls_snapshot().decode);
  assert(lie_flow_request(f[0], 1) == LIE_FLOW_OK);
  assert(lie_flow_request(f[1], 13) == LIE_FLOW_OK);
  assert(lie_inference_prepare(rows, 2, 2, &batch, &e) == LIE_OK &&
         rows[0].reservation.tokens == 1 && rows[1].reservation.tokens == 13);
  fake_barrier_arm();
  cancel_arg a = {s[0], f[0]};
  pthread_t t;
  assert(!pthread_create(&t, NULL, cancel_during, &a));
  assert(lie_inference_run(&batch, &e) == LIE_OK);
  assert(!pthread_join(t, NULL));
  assert(rows[0].burst.status == LIE_CANCELLED && !rows[0].burst.emitted);
  assert(rows[1].burst.status == LIE_OK && rows[1].burst.emitted == 13 &&
         rows[1].burst.position == prompt_count+13);
  for (unsigned i = 0; i < 2; ++i) {
    assert(lie_flow_abort(f[i], rows[i].reservation.ticket, 1) == LIE_FLOW_OK);
    assert(lie_sequence_close(&s[i], &e) == LIE_OK);
    assert(lie_flow_destroy(&f[i]) == LIE_FLOW_OK);
  }
  assert(lie_model_close(&m, &e) == LIE_OK);
}
static void invalid_burst(void) {
  lie_model *m = NULL;
  lie_model_options options = {LIE_EXECUTOR_ABI,sizeof(options), 128, 4,LIE_ROPE_NATIVE};
  assert(lie_backend_open_mtp(":fixture:", &options, 2, ":wide-fixture:", 0, &m, NULL) == LIE_OK);
  lie_inference_row rows[2] = {0};
  lie_sequence *seq[2] = {0};
  lie_flow *flow[2] = {0};
  const char *texts[] = {"LONG", "BAD-POSITION"};
  for (unsigned i = 0; i < 2; ++i) {
    lie_chat_message message = {LIE_CHAT_USER, texts[i], strlen(texts[i])};
    int32_t tokens[4];size_t n = 0;
    assert(lie_model_chat_tokens(m, &message, 1, tokens, 4, &n, NULL) == LIE_OK);
    assert(lie_sequence_create(m, &seq[i], NULL) == LIE_OK);
    assert(lie_sequence_prefill(seq[i], tokens, n, NULL) == LIE_OK);
    lie_flow_options fo = {1, 4096, 32768};
    assert(lie_flow_create(&fo, &flow[i]) == LIE_FLOW_OK);
    assert(lie_flow_request(flow[i], 13) == LIE_FLOW_OK);
    rows[i] = (lie_inference_row){.sequence=seq[i],.flow=flow[i],.position=4,.context=128,.vocab=2048,.step_tokens=13};
  }
  lie_inference_batch batch;
  assert(lie_inference_prepare(rows, 2, 2, &batch, NULL) == LIE_OK);
  assert(lie_inference_run(&batch, NULL) == LIE_BACKEND_FAILED);
  for (unsigned i = 0; i < 2; ++i) {
    assert(rows[i].burst.status == LIE_BACKEND_FAILED && !rows[i].burst.emitted);
    assert(lie_flow_abort(flow[i], rows[i].reservation.ticket, 1) == LIE_FLOW_OK);
    assert(lie_flow_destroy(&flow[i]) == LIE_FLOW_OK);
    assert(lie_sequence_close(&seq[i], NULL) == LIE_OK);
  }
  assert(lie_model_close(&m, NULL) == LIE_OK);
}
/* Independent core jobs, not choices: a retained consumer loan must survive
 * another job's in-flight speculative cancellation and exactly-once retire. */
static void core_cancelled_burst(void) {
  fake_calls_reset();
  lie_core_options o;
  lie_core_options_init(&o);
  o.model_path = ":fixture:";
  o.mtp_model_path = ":wide-fixture:";
  o.context = 128;
  o.chunk = 4;
  o.max_active = 2;
  o.prefix_cache_bytes = 0;
  lie_core *c = lie_core_create(&o);
  assert(c);
  ready(c, LIE_READY);
  int32_t tokens[] = {1, 10, 10, 10};
  lie_core_request r;
  lie_core_request_init(&r);
  r.kind = LIE_INPUT_TOKENS;
  r.tokens = tokens;
  r.token_count = 4;
  r.max_tokens = 19;
  lie_job *a = NULL, *b = NULL;
  fake_barrier_arm_phase(FAKE_PREFILL);
  assert(lie_core_submit(c, &r, &a) == LIE_OK);
  fake_barrier_wait();
  assert(lie_core_submit(c, &r, &b) == LIE_OK);
  lie_flow_state flow = {0};
  assert(lie_flow_snapshot(lie_job_flow(a), &flow) == LIE_FLOW_OK &&
         flow.demand > 0 && flow.demand < 13);
  assert(lie_flow_request(lie_job_flow(a), 13 - flow.demand) == LIE_FLOW_OK);
  assert(lie_flow_snapshot(lie_job_flow(b), &flow) == LIE_FLOW_OK &&
         flow.demand > 0 && flow.demand < 13);
  unsigned initial = (unsigned)flow.demand;
  fake_barrier_release();
  lie_flow_event held = next(a);
  assert(held.end == LIE_FLOW_ACTIVE && held.tokens == 13 &&
         held.bytes == 13 * 256 && held.token_offset == 0);
  unsigned char saved[13 * 256];
  memcpy(saved, held.data, sizeof(saved));
  lie_flow_event prior = next(b);
  assert(prior.end == LIE_FLOW_ACTIVE && prior.tokens == initial &&
         prior.token_offset == 0 && prior.bytes == initial * 256);
  assert(lie_flow_release(lie_job_flow(b), prior.ticket) == LIE_FLOW_OK);
  lie_core_info ci = {0};
  assert(lie_flow_snapshot(lie_job_flow(a), &flow) == LIE_FLOW_OK &&
         flow.borrowed == 1 && !flow.demand && !flow.in_flight);
  /* Initial credits are consumed. Only the new speculative call is cancelled;
   * already confirmed IDs and counters must remain available after retirement. */
  fake_barrier_arm();
  assert(lie_flow_request(lie_job_flow(b), 13) == LIE_FLOW_OK);
  fake_barrier_wait();
  lie_core_snapshot(c, &ci);
  assert(ci.active == 2 && ci.executor_phase == LIE_EXECUTOR_DECODE);
  lie_job_cancel(b);
  assert(lie_flow_snapshot(lie_job_flow(b), &flow) == LIE_FLOW_OK &&
         flow.in_flight == 1 && flow.dispatch_started == 1 &&
         flow.published_tokens == initial);
  /* Cancellation cannot release numerical work before the executor returns. */
  lie_job_info info = {0};
  lie_job_snapshot(b, &info);
  assert(!info.retired);
  assert(!memcmp(saved, held.data, sizeof(saved)));
  fake_barrier_release();
  lie_flow_event cancelled = next(b);
  assert(cancelled.end == LIE_FLOW_CANCELLED && !cancelled.tokens);
  for (unsigned n = 0; n < 5000; ++n) {
    lie_job_snapshot(b, &info);
    if (info.retired) break;
    pause_short();
  }
  assert(info.retired && info.finish == LIE_FINISH_CANCEL &&
         info.output_tokens == initial && info.mtp_drafted == initial - 1 &&
         info.mtp_accepted == initial - 1 && info.decode_calls == 2);
  size_t count = 1;
  int32_t output[19];
  assert(lie_job_output_tokens(b, output, 19, &count) == LIE_OK && count == initial);
  for (size_t i = 0; i < count; ++i) assert(output[i] == 1000);
  assert(lie_flow_snapshot(lie_job_flow(b), &flow) == LIE_FLOW_OK &&
         !flow.in_flight && !flow.borrowed && !flow.queued &&
         !flow.dispatch_started && flow.published_tokens == initial);
  assert(lie_flow_next(lie_job_flow(b), &cancelled) == LIE_FLOW_CLOSED);
  assert(!memcmp(saved, held.data, sizeof(saved)));
  assert(lie_flow_release(lie_job_flow(a), held.ticket) == LIE_FLOW_OK);
  assert(lie_flow_request(lie_job_flow(a), 6) == LIE_FLOW_OK);
  lie_flow_event tail = next(a);
  assert(tail.end == LIE_FLOW_ACTIVE && tail.tokens == 6 &&
         tail.bytes == 6 * 256 && tail.token_offset == 13);
  assert(lie_flow_release(lie_job_flow(a), tail.ticket) == LIE_FLOW_OK);
  assert(next(a).end == LIE_FLOW_COMPLETE);
  lie_job_snapshot(a, &info);
  assert(info.retired && info.output_tokens == 19 && info.decode_calls == 2 &&
         info.mtp_accepted == 17 && info.mtp_drafted == 17);
  assert(lie_job_output_tokens(a, output, 19, &count) == LIE_OK && count == 19);
  for (size_t i = 0; i < count; ++i) assert(output[i] == 1000);
  for (unsigned n = 0; n < 5000; ++n) {
    lie_core_snapshot(c, &ci);
    if (ci.completed_requests == 1 && ci.cancelled_requests == 1) break;
    pause_short();
  }
  assert(ci.state == LIE_READY && !ci.active && !ci.queued &&
         !ci.output_blocked && ci.completed_requests == 1 &&
         ci.cancelled_requests == 1 && !ci.failed_requests &&
         ci.generated_tokens == 19 + initial && ci.cancel_during_decode == 1);
  fake_calls calls = fake_calls_snapshot();
  assert(calls.create == 2 && calls.close == 2);
  lie_job_release(a);
  lie_job_release(b);
  lie_core_stop(c);
  ready(c, LIE_STOPPED);
  lie_core_destroy(c);
}
int main(void) {
  family(":fixture:", 8);
  family(":wide-fixture:", 13);
  cache_state(":fixture:");
  cache_state(":wide-fixture:");
  cache_identity();
  dispatch();
  invalid_burst();
  core_cancelled_burst();
  puts("Model-neutral MTP bursts, credits, cancellation and output bounds: "
       "PASS (NOT-INFERENCE)");
}
