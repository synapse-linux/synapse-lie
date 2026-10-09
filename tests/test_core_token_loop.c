/* SPDX-License-Identifier: MIT */
/* Synthetic executor lifetimes/accounting; NOT GPU inference or quality. */
#include "lie/core.h"
#include <assert.h>
#include <poll.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
static void pause_short(void) {
  struct timespec t = {0, 1000000};
  nanosleep(&t, NULL);
}
static void wait_state(lie_core *c, lie_core_state state) {
  for (unsigned k = 0; k < 5000; ++k) {
    lie_core_info i;
    lie_core_snapshot(c, &i);
    if (i.state == state)
      return;
    pause_short();
  }
  assert(!"state deadline");
}
static lie_job *submit(lie_core *c, const char *text) {
  lie_core_request r;
  lie_core_request_init(&r);
  lie_chat_message m = {LIE_CHAT_USER, text, strlen(text)};
  r.chat.messages = &m;
  r.chat.count = 1;
  r.chat.reasoning.mode = LIE_THINKING_ON;
  r.max_tokens = 320;
  lie_job *j = NULL;
  assert(!lie_core_submit(c, &r, &j));
  return j;
}
static lie_job_info consume(lie_job *j) {
  lie_flow *flow = lie_job_flow(j);
  assert(flow);
  bool done = false;
  for (unsigned k = 0; k < 20000 && !done; ++k) {
    lie_flow_event e;
    lie_flow_status rc = lie_flow_next(flow, &e);
    if (rc == LIE_FLOW_OK) {
      if (e.end != LIE_FLOW_ACTIVE) {
        assert(e.end == LIE_FLOW_COMPLETE || e.end == LIE_FLOW_CANCELLED);
        done = true;
      } else {
        assert(lie_flow_release(flow, e.ticket) == LIE_FLOW_OK);
        (void)lie_flow_request(flow, e.tokens);
      }
    } else {
      assert(rc == LIE_FLOW_WOULD_BLOCK);
      pause_short();
    }
  }
  assert(done);
  lie_job_info info;
  for (unsigned k = 0; k < 5000; ++k) {
    lie_job_snapshot(j, &info);
    if (info.retired)
      return info;
    pause_short();
  }
  assert(!"retire deadline");
  return info;
}
static void run(bool mtp) {
  lie_core_options o;
  lie_core_options_init(&o);
  o.model_path = ":fixture:";
  o.context = 2048;
  o.chunk = 4;
  o.max_active = 2;
  o.prefix_cache_bytes = 0;
  if (mtp) {
    o.mtp_model_path = ":wide-fixture:";
    o.mtp_draft_tokens = 12;
  }
  lie_core *c = lie_core_create(&o);
  assert(c);
  wait_state(c, LIE_READY);
  int32_t reference[256];
  size_t count = 0;
  for (unsigned mode = 0; mode < 3; ++mode) {
    lie_loop_options policy;
    lie_loop_options_init(&policy);
    policy.mode = (lie_loop_mode)mode;
    assert(lie_core_set_loop_policy(c, &policy, NULL) == LIE_OK);
    lie_job *j = submit(c, "TOKEN-LOOP"), *peer = submit(c, "normal");
    /* Even queued/admitted jobs retain their own mode after this change. */
    policy.mode = LIE_LOOP_OFF;
    assert(lie_core_set_loop_policy(c, &policy, NULL) == LIE_OK);
    lie_job_info info = consume(j), other = consume(peer);
    assert(other.finish == LIE_FINISH_STOP && other.output_tokens == 8);
    lie_loop_report r;
    lie_loop_report_init(&r);
    assert(lie_job_loop_snapshot(j, &r, NULL) == LIE_OK);
    if (mode != LIE_LOOP_STOP) {
      assert(info.finish == LIE_FINISH_STOP && info.output_tokens == 256);
      int32_t ids[256];
      assert(lie_job_output_tokens(j, ids, 256, &count) == LIE_OK &&
             count == 256);
      if (mode == LIE_LOOP_OFF)
        memcpy(reference, ids, sizeof(ids));
      else
        assert(!memcmp(reference, ids, sizeof(ids)));
    } else {
      assert(info.finish == LIE_FINISH_CANCEL &&
             !strcmp(info.error, "generation_loop_detected"));
      assert(info.output_tokens >= 128 &&
             info.output_tokens < 128 + (mtp ? 13 : 1));
      assert(r.stopped);
    }
    if (mode == LIE_LOOP_OFF)
      assert(!r.observed_tokens && !r.episodes);
    else
      assert(r.observed_tokens == info.output_tokens && r.episodes == 1 &&
             r.period_tokens == 4 && r.reasoning && r.detected_at == 128 &&
             r.start_offset == 0);
    lie_job_release(j);
    lie_job_release(peer);
  }
  lie_loop_info i;
  lie_loop_info_init(&i);
  assert(lie_core_loop_snapshot(c, &i, NULL) == LIE_OK);
  assert(i.detected_jobs == 2 && i.episodes == 2 && i.reasoning_episodes == 2 &&
         !i.answer_episodes && i.stopped_jobs == 1);
  assert(i.last.period_tokens == 4 && i.last.stopped &&
         i.last_mode == LIE_LOOP_STOP && i.policy.mode == LIE_LOOP_OFF);
  lie_core_info core;
  lie_core_snapshot(c, &core);
  assert(core.state == LIE_READY && !core.failed_requests &&
         core.cancelled_requests == 1);
  lie_loop_info bad = {0}, saved = bad;
  assert(lie_core_loop_snapshot(c, &bad, NULL) == LIE_INVALID &&
         !memcmp(&bad, &saved, sizeof(bad)));
  lie_core_stop(c);
  wait_state(c, LIE_STOPPED);
  lie_core_destroy(c);
}
int main(void) {
  run(false);
  if (LIE_MTP)
    run(true);
  puts("PASS: admission copies, unchanged report output, isolated loop "
       "cancellation, AR/MTP physical usage (CPU only).");
}
