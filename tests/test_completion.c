/* SPDX-License-Identifier: MIT */
/* CPU fixture: terminal observation, not model inference or quality. */
#include "lie/core.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
static void pause_short(void) {
  struct timespec t = {0, 1000000};
  nanosleep(&t, NULL);
}
static void wait_state(lie_core *c, lie_core_state wanted) {
  for (unsigned k = 0; k < 5000; ++k) {
    lie_core_info i;
    lie_core_snapshot(c, &i);
    if (i.state == wanted)
      return;
    pause_short();
  }
  assert(!"state deadline");
}
static void run(bool mtp) {
  lie_core_options o;
  lie_core_options_init(&o);
  o.model_path = ":fixture:";
  o.context = 2048;
  o.chunk = 3;
  o.max_active = 2;
  o.prefix_cache_bytes = 0;
  if (mtp) {
    o.mtp_model_path = ":wide-fixture:";
    o.mtp_draft_tokens = 12;
  }
  lie_core *c = lie_core_create(&o);
  assert(c);
  wait_state(c, LIE_READY);
  assert(lie_core_diagnostics_enable(c, true, NULL) == LIE_OK);
  const char *text[] = {"REASONING",
                        "REASONING-UNCLOSED",
                        "REASONING-PARTIAL",
                        "REASONING-CLOSED-EMPTY",
                        "EMPTY",
                        "EMPTY",
                        "REASONING",
                        "REASONING",
                        "REASONING-WHITESPACE", "REASONING-WHITESPACE-TEXT",
                        "WHITESPACE", "WHITESPACE-STOP", "REASONING-UTF8-SPACE"};
  for (unsigned k = 0; k < sizeof(text)/sizeof(*text); ++k) {
    lie_core_request r;
    lie_core_request_init(&r);
    lie_chat_message m = {LIE_CHAT_USER, text[k], strlen(text[k])};
    r.chat.messages = &m;
    r.chat.count = 1;
    bool thinking = k != 5 && k != 10 && k != 11;
    r.chat.reasoning.mode = thinking ? LIE_THINKING_ON : LIE_THINKING_OFF;
    r.max_tokens = k == 6 ? 4 : 512;
    if (k == 7 || k == 11) {
      r.stop[0] = k == 7 ? "Final" : "STOP";
      r.stop_count = 1;
    }
    lie_job *j = NULL;
    assert(lie_core_submit(c, &r, &j) == 0);
    lie_flow *f = lie_job_flow(j);
    assert(f);
    bool done = false;
    for (unsigned n = 0; n < 10000 && !done; ++n) {
      lie_flow_event e;
      lie_flow_status rc = lie_flow_next(f, &e);
      if (rc == LIE_FLOW_WOULD_BLOCK) {
        pause_short();
        continue;
      }
      assert(rc == LIE_FLOW_OK);
      if (e.end != LIE_FLOW_ACTIVE) {
        assert(e.end == LIE_FLOW_COMPLETE);
        done = true;
      } else {
        assert(lie_flow_release(f, e.ticket) == LIE_FLOW_OK);
        (void)lie_flow_request(f, e.tokens);
      }
    }
    assert(done);
    lie_job_completion_info v;
    lie_job_completion_info_init(&v);
    for (unsigned n = 0; n < 5000; ++n) {
      assert(lie_job_completion_snapshot(j, &v, NULL) == LIE_OK);
      if (v.retired)
        break;
      pause_short();
    }
    assert(v.retired && v.job_id && v.thinking == thinking);
    assert(v.reasoning_open == (k == 1 || k == 2 || k == 4 || k == 6));
    assert(v.close_seen == (k == 0 || k == 3 || k == 7 || k == 8 || k == 9 || k == 12));
    assert(v.pending_close_bytes == (k == 2 ? 5u : 0u));
    assert(v.finish == (k == 6 ? LIE_FINISH_LENGTH : LIE_FINISH_STOP));
    assert(v.terminal_token == (k != 6 && k != 7 && k != 11 ? 2047 : -1) &&
           v.stop_string == (k == 7 || k == 11));
    assert(v.answer_whitespace_only == (k == 8 || k == 10 || k == 11));
    if(k >= 8)assert(v.has_answer);
    if (k == 0)
      assert(v.has_answer && v.output_tokens > v.reasoning_tokens);
    if (k >= 1 && k <= 5)
      assert(!v.has_answer);
    if (k == 4 || k == 5)
      assert(!v.output_tokens && !v.reasoning_tokens);
    lie_job_info physical;
    lie_job_snapshot(j, &physical);
    assert(v.output_tokens == physical.output_tokens &&
           v.reasoning_tokens == physical.reasoning_tokens);
    lie_job_completion_info bad = {0}, saved = bad;
    assert(lie_job_completion_snapshot(j, &bad, NULL) == LIE_INVALID &&
           !memcmp(&bad, &saved, sizeof(bad)));
    lie_completion_info aggregate;
    lie_completion_info_init(&aggregate);
    for (unsigned n = 0; n < 5000; ++n) {
      assert(lie_core_completion_snapshot(c, &aggregate, NULL) == LIE_OK);
      if (aggregate.retired_jobs == k + 1)
        break;
      pause_short();
    }
    assert(aggregate.retired_jobs == k + 1 &&
           !memcmp(&v, &aggregate.last, sizeof(v)));
    lie_job_release(j);
  }
  lie_completion_info i;
  lie_completion_info_init(&i);
  assert(lie_core_completion_snapshot(c, &i, NULL) == LIE_OK);
  assert(i.empty_open == 3 && i.empty_closed == 1 && i.empty_no_reasoning == 1);
  assert(i.stop_token_known == 10 && !i.stop_token_unknown);
  assert(i.whitespace_only == 2); /* Stop-filtered whitespace is not a natural stop. */
  lie_diagnostics_info d;
  lie_diagnostics_info_init(&d);
  assert(lie_core_diagnostics_snapshot(c, &d, NULL) == LIE_OK && d.valid);
  assert(d.prefill_shapes[0].calls && d.prefill_shapes[1].calls);
  assert(d.prefill.calls ==
         d.prefill_shapes[0].calls + d.prefill_shapes[1].calls);
  assert(d.prefill.tokens ==
         d.prefill_shapes[0].tokens + d.prefill_shapes[1].tokens);
  assert(d.prefill.duration_ns ==
         d.prefill_shapes[0].duration_ns + d.prefill_shapes[1].duration_ns);
  assert(d.last_prefill_job == i.last.job_id);
  lie_core_stop(c);
  wait_state(c, LIE_STOPPED);
  lie_core_destroy(c);
}
int main(void) {
  run(false);
  run(true);
  puts("completion observation fixtures passed (NOT-INFERENCE)");
}
