/* SPDX-License-Identifier: MIT */
/* Shared-core credit/loan lifetime fixtures. NOT MODEL INFERENCE. */
#include "lie/core.h"
#include "fake_executor.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void pause_short(void) {
  struct timespec t = {0, 1000000}; nanosleep(&t, NULL);
}
static lie_core_info ready(lie_core *c, lie_core_state state) {
  lie_core_info info = {0};
  for (unsigned i = 0; i < 5000; ++i) {
    lie_core_snapshot(c, &info);
    if (info.state == state) return info;
    pause_short();
  }
  assert(!"core deadline"); return info;
}
static lie_flow_event next(lie_job *j) {
  lie_flow_event event = {0};
  for (unsigned i = 0; i < 5000; ++i) {
    lie_flow_status s = lie_flow_next(lie_job_flow(j), &event);
    if (s == LIE_FLOW_OK) return event;
    assert(s == LIE_FLOW_WOULD_BLOCK); pause_short();
  }
  assert(!"output deadline"); return event;
}
static void stop(lie_core *c) {
  lie_core_stop(c); ready(c, LIE_STOPPED); lie_core_destroy(c);
}
static lie_job_info retired(lie_job *j) {
  lie_job_info info = {0};
  for (unsigned i = 0; i < 5000; ++i) {
    lie_job_snapshot(j, &info);
    if (info.retired) return info;
    pause_short();
  }
  assert(!"job retirement deadline"); return info;
}
static lie_core *create(const char *predictor) {
  lie_core_options o; lie_core_options_init(&o);
  o.model_path = ":fixture:"; o.mtp_model_path = predictor;
  o.context = 128; o.chunk = 4; o.max_active = 2; o.prefix_cache_bytes = 0;
  lie_core *c = lie_core_create(&o); assert(c); ready(c, LIE_READY); return c;
}
static lie_core_request request(void) {
  static const int32_t tokens[] = {1, 10, 10, 10};
  lie_core_request r; lie_core_request_init(&r);
  r.kind = LIE_INPUT_TOKENS; r.tokens = tokens; r.token_count = 4; r.max_tokens = 24;
  return r;
}
static size_t initial(const char *mode, const char *predictor, unsigned fallback) {
  assert(setenv("LIE_CORE_MTP_CREDIT_BURSTS", mode, 1) == 0);
  lie_core *c = create(predictor); lie_core_request r = request();
  lie_logit_bias bias = {1, 0.5F};
  if (fallback == 1) { r.stop[0] = "never"; r.stop_count = 1; }
  if (fallback == 2) r.generation.logprobs = 1;
  if (fallback == 3) { r.generation.logit_bias = &bias; r.generation.logit_bias_count = 1; }
  lie_job *a = NULL, *b = NULL;
  fake_barrier_arm_phase(FAKE_PREFILL);
  assert(lie_core_submit(c, &r, &a) == LIE_OK); fake_barrier_wait();
  assert(lie_core_submit(c, &r, &b) == LIE_OK);
  lie_job_info info; lie_job_snapshot(a, &info);
  uint64_t expected = 8;
  if (LIE_TEST_MTP_CREDIT_WINDOW && strcmp(mode, "2") == 0 &&
      info.max_decode_output_tokens > 4)
    expected = (uint64_t)info.max_decode_output_tokens * 2;
  if (!predictor || fallback) assert(info.max_decode_output_tokens == 1);
  lie_flow_state fa, fb;
  assert(lie_flow_snapshot(lie_job_flow(a), &fa) == LIE_FLOW_OK && fa.demand == expected);
  assert(lie_flow_snapshot(lie_job_flow(b), &fb) == LIE_FLOW_OK && fb.demand == expected);
  assert(fa.storage_bytes == fb.storage_bytes && !fa.queued && !fa.borrowed);
  lie_job_cancel(a); lie_job_cancel(b); fake_barrier_release();
  assert(next(a).end == LIE_FLOW_CANCELLED && next(b).end == LIE_FLOW_CANCELLED);
  lie_job_release(a); lie_job_release(b); stop(c); return fa.storage_bytes;
}
static lie_flow_state blocked(lie_job *j, unsigned published) {
  lie_flow_state s = {0};
  for (unsigned i = 0; i < 5000; ++i) {
    assert(lie_flow_snapshot(lie_job_flow(j), &s) == LIE_FLOW_OK);
    if (s.published_tokens == published && !s.in_flight && !s.demand) return s;
    assert(s.published_tokens <= published); pause_short();
  }
  assert(!"backpressure deadline"); return s;
}
static void held_loan_and_cancel(void) {
  assert(setenv("LIE_CORE_MTP_CREDIT_BURSTS", "2", 1) == 0);
  lie_core *c = create(":fixture:"); lie_core_request r = request();
  lie_job *a = NULL, *b = NULL;
  assert(lie_core_submit(c, &r, &a) == LIE_OK);
  const unsigned limit = LIE_TEST_MTP_CREDIT_WINDOW ? 16 : 8;
  lie_flow_event held = next(a); assert(held.tokens == 8 && held.bytes == 8 * 256);
  unsigned char saved[8 * 256]; memcpy(saved, held.data, sizeof(saved));
  lie_flow_state first = blocked(a, limit);
  assert(first.borrowed == 1 && first.queued == (limit / 8 - 1));
  for (unsigned i = 0; i < 8; ++i) {
    pause_short(); lie_flow_state now = blocked(a, limit);
    assert(now.storage_bytes == first.storage_bytes && now.queued + now.borrowed <= 8);
    assert(memcmp(saved, held.data, sizeof(saved)) == 0);
  }
  assert(lie_core_submit(c, &r, &b) == LIE_OK);
  for (unsigned total = 0; total < limit; total += 8) {
    lie_flow_event e = next(b); assert(e.tokens == 8 && e.token_offset == total);
    assert(lie_flow_release(lie_job_flow(b), e.ticket) == LIE_FLOW_OK);
  }
  blocked(b, limit);
  fake_barrier_arm();
  assert(lie_flow_request(lie_job_flow(b), 8) == LIE_FLOW_OK); fake_barrier_wait();
  lie_job_cancel(b); lie_job_info info; lie_job_snapshot(b, &info); assert(!info.retired);
  assert(memcmp(saved, held.data, sizeof(saved)) == 0);
  fake_barrier_release(); assert(next(b).end == LIE_FLOW_CANCELLED);
  info = retired(b); assert(info.output_tokens == limit);
  assert(lie_flow_release(lie_job_flow(a), held.ticket) == LIE_FLOW_OK);
  if (limit == 16) {
    lie_flow_event e = next(a); assert(e.tokens == 8 && e.token_offset == 8);
    assert(lie_flow_release(lie_job_flow(a), e.ticket) == LIE_FLOW_OK);
  }
  assert(lie_flow_request(lie_job_flow(a), 24 - limit) == LIE_FLOW_OK);
  unsigned total = limit;
  while (total < 24) {
    lie_flow_event e = next(a); assert(e.tokens == 8 && e.token_offset == total);
    total += (unsigned)e.tokens;
    assert(lie_flow_release(lie_job_flow(a), e.ticket) == LIE_FLOW_OK);
  }
  assert(next(a).end == LIE_FLOW_COMPLETE);
  info = retired(a); assert(info.output_tokens == 24);
  lie_job_release(a); lie_job_release(b); stop(c);
}

/* A provider may legitimately publish only its seed token in the first burst.
 * Hold that token's consumer loan until the owner has selected the next
 * executor budget. This observes dispatch clipping, not just initial demand.
 * The synthetic executor does not establish a model-quality consequence. */
static void short_first_burst(const char *mode) {
  assert(setenv("LIE_CORE_MTP_CREDIT_BURSTS", mode, 1) == 0);
  fake_mtp_short_first_burst(true);
  lie_core *c = create(":fixture:");
  lie_core_request r = request();
  lie_job *job = NULL;
  fake_barrier_arm_phase(FAKE_MTP_SECOND_BURST);
  assert(lie_core_submit(c, &r, &job) == LIE_OK);
  lie_flow_event held = next(job);
  assert(held.end == LIE_FLOW_ACTIVE && held.tokens == 1);
  fake_barrier_wait();
  const unsigned expected = LIE_TEST_MTP_CREDIT_WINDOW && strcmp(mode, "2") == 0 ? 8 : 7;
  assert(fake_mtp_second_burst_limit() == expected);
  /* Cancelling while this second budget is reserved must preserve the one
   * already accepted token and release the outstanding consumer loan. */
  lie_job_cancel(job);
  assert(lie_flow_release(lie_job_flow(job), held.ticket) == LIE_FLOW_OK);
  fake_barrier_release();
  assert(next(job).end == LIE_FLOW_CANCELLED);
  assert(retired(job).output_tokens == 1);
  lie_job_release(job);
  stop(c);
  fake_mtp_short_first_burst(false);
}
int main(void) {
  for (const char **p = (const char *[]) {":fixture:", ":wide-fixture:", NULL}; *p; ++p) {
    size_t legacy = initial("1", *p, 0);
    assert(initial("2", *p, 0) == legacy);
    assert(initial("invalid", *p, 0) == legacy);
  }
  for (unsigned fallback = 0; fallback < 4; ++fallback) initial("2", NULL, fallback);
  for (unsigned fallback = 1; fallback < 4; ++fallback) initial("2", ":fixture:", fallback);
  held_loan_and_cancel();
  short_first_burst("1");
  short_first_burst("2");
  assert(unsetenv("LIE_CORE_MTP_CREDIT_BURSTS") == 0);
  return 0;
}
