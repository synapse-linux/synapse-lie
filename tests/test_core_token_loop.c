/* SPDX-License-Identifier: MIT */
/* Synthetic executor lifetimes/accounting; NOT GPU inference or quality. */
#include "lie/core.h"
#include "fake_executor.h"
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
static lie_job *submit_with(lie_core *c, const char *text, bool thinking,
                            unsigned limit, unsigned budget) {
  lie_core_request r;
  lie_core_request_init(&r);
  lie_chat_message m = {LIE_CHAT_USER, text, strlen(text)};
  r.chat.messages = &m;
  r.chat.count = 1;
  r.chat.reasoning.mode = thinking ? LIE_THINKING_ON : LIE_THINKING_OFF;
  r.chat.reasoning.budget_tokens = budget;
  r.max_tokens = limit;
  lie_job *j = NULL;
  assert(!lie_core_submit(c, &r, &j));
  return j;
}
static lie_job *submit(lie_core *c, const char *text) {
  return submit_with(c, text, true, 320, 0);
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
      struct pollfd fd = {lie_flow_fd(flow, LIE_FLOW_OUTPUT_READY), POLLIN, 0};
      assert(poll(&fd, 1, 1000) >= 0);
      assert(lie_flow_drain(flow, LIE_FLOW_OUTPUT_READY) == LIE_FLOW_OK);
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
static lie_loop_info loops(lie_core *c) {
  lie_loop_info i;
  lie_loop_info_init(&i);
  assert(lie_core_loop_snapshot(c, &i, NULL) == LIE_OK);
  return i;
}
static lie_loop_info retired_loop(lie_core *c) {
  for (unsigned k = 0; k < 5000; ++k) {
    lie_loop_info i = loops(c);
    if (i.last_job_retired) return i;
    pause_short();
  }
  assert(!"loop retirement deadline");
  return loops(c);
}
static void live_retirement(lie_core *c) {
  lie_loop_options policy;
  lie_loop_options_init(&policy);
  assert(lie_core_set_loop_policy(c, &policy, NULL) == LIE_OK);
  lie_loop_info prior = loops(c);
  lie_job *j = submit(c, "TOKEN-LOOP");
  size_t tokens = 0;
  for (unsigned k = 0; k < 20000 && tokens < 128; ++k) {
    lie_flow_event e;
    lie_flow_status rc = lie_flow_next(lie_job_flow(j), &e);
    if (rc == LIE_FLOW_WOULD_BLOCK) { pause_short(); continue; }
    assert(rc == LIE_FLOW_OK && e.end == LIE_FLOW_ACTIVE);
    tokens += e.tokens;
    assert(lie_flow_release(lie_job_flow(j), e.ticket) == LIE_FLOW_OK);
    if (tokens < 128) assert(lie_flow_request(lie_job_flow(j), e.tokens) == LIE_FLOW_OK);
  }
  assert(tokens >= 128);
  lie_loop_info live = loops(c);
  assert(live.episodes == prior.episodes + 1 && live.last.active &&
         !live.last_job_retired && live.last_job_id != prior.last_job_id);
  /* Retiring an unrelated job must not retire the last repeating job. */
  lie_job *peer = submit(c, "normal");
  assert(consume(peer).finish == LIE_FINISH_STOP);
  lie_job_release(peer);
  live = loops(c);
  assert(live.last.active && !live.last_job_retired);
  lie_job_cancel(j);
  assert(consume(j).finish == LIE_FINISH_CANCEL);
  lie_loop_info done = retired_loop(c);
  assert(done.last_job_id == live.last_job_id && done.last.active &&
         done.episodes == live.episodes && !done.last.stopped);
  lie_job_release(j);
  peer = submit(c, "normal");
  assert(consume(peer).finish == LIE_FINISH_STOP);
  lie_job_release(peer);
  lie_loop_info later = loops(c);
  assert(later.last_job_retired && later.last_job_id == done.last_job_id &&
         !memcmp(&later.last, &done.last, sizeof(done.last)));
}
static void close_reasoning(lie_core *c) {
  lie_loop_options policy;
  lie_loop_options_init(&policy);
  policy.mode = LIE_LOOP_CLOSE_REASONING;
  assert(lie_core_set_loop_policy(c, &policy, NULL) == LIE_OK);
  const unsigned close_tokens = strlen("\n</think>\n\n");
  for (unsigned budget = 0; budget <= 240; budget += 240) {
    lie_job *j = submit_with(c, "TOKEN-LOOP", true, 320, budget);
    lie_job_info i = consume(j);
    assert(i.finish == LIE_FINISH_STOP && !i.error[0]);
    assert(i.forced_reasoning_tokens == close_tokens && i.reasoning_token_limit == budget);
    assert(i.reasoning_tokens >= 128 && i.reasoning_tokens < 160);
    assert(i.output_tokens > i.reasoning_tokens + 2);
    lie_job_release(j);
  }
  /* An early explicit request budget still closes before the detector can fire. */
  lie_job *j = submit_with(c, "TOKEN-LOOP", true, 320, 24);
  lie_job_info i = consume(j);
  assert(i.finish == LIE_FINISH_STOP && i.forced_reasoning_tokens == close_tokens);
  assert(i.reasoning_tokens <= 24);
  lie_loop_report r;
  lie_loop_report_init(&r);
  assert(lie_job_loop_snapshot(j,&r,NULL)==LIE_OK && !r.episodes);
  lie_job_release(j);
  j = submit_with(c, "TOKEN-LOOP", true, 132, 0);
  i = consume(j);
  assert(i.finish == LIE_FINISH_LENGTH && !i.forced_reasoning_tokens);
  lie_job_release(j);
  j = submit_with(c, "TOKEN-LOOP", false, 320, 0);
  i = consume(j);
  assert(i.finish == LIE_FINISH_STOP && i.output_tokens == 256 &&
         !i.reasoning_tokens && !i.forced_reasoning_tokens);
  assert(lie_job_loop_snapshot(j,&r,NULL)==LIE_OK && r.episodes==1 && !r.reasoning);
  lie_job_release(j);
  j = submit(c, "normal");
  i = consume(j);
  assert(i.finish == LIE_FINISH_STOP && i.output_tokens == 8 && !i.forced_reasoning_tokens);
  lie_job_release(j);

  /* An unusably short inherited budget does not invalidate the separate loop policy. */
  lie_generation_policy defaults;
  lie_generation_policy_init(&defaults);
  defaults.reasoning.mode = LIE_THINKING_ON;
  defaults.reasoning.budget_tokens = close_tokens - 1;
  assert(lie_core_set_generation_policy(c, &defaults, NULL) == LIE_OK);
  j = submit(c, "TOKEN-LOOP");
  i = consume(j);
  assert(i.finish == LIE_FINISH_STOP && !i.reasoning_token_limit);
  assert(i.forced_reasoning_tokens == close_tokens);
  lie_job_release(j);
}
static void run(bool mtp) {
  lie_core_options o;
  lie_core_options_init(&o);
  o.model_path = ":fixture-reasoning-suffix:";
  o.context = 4096;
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
  assert(i.last.period_tokens == 4 && i.last.stopped && i.last_job_retired &&
         i.last_mode == LIE_LOOP_STOP && i.policy.mode == LIE_LOOP_OFF);
  lie_core_info core;
  lie_core_snapshot(c, &core);
  assert(core.state == LIE_READY && !core.failed_requests &&
         core.cancelled_requests == 1);
  lie_loop_info bad = {0}, saved = bad;
  assert(lie_core_loop_snapshot(c, &bad, NULL) == LIE_INVALID &&
         !memcmp(&bad, &saved, sizeof(bad)));
  lie_loop_info_init(&bad);
  bad.abi_version = LIE_TOKEN_LOOP_ABI; /* Old core-total tag, same destination. */
  saved = bad;
  assert(lie_core_loop_snapshot(c, &bad, NULL) == LIE_INVALID &&
         !memcmp(&bad, &saved, sizeof(bad)));
  live_retirement(c);
  live_retirement(c); /* A new hit resets a previous retirement. */
  close_reasoning(c);
  /* A long cycle from Mini's measured range, through the normal decode owner.
   * Earlier short-budget tests changed the core defaults. Restore them here. */
  lie_generation_policy defaults;
  lie_generation_policy_init(&defaults);
  assert(lie_core_set_generation_policy(c, &defaults, NULL) == LIE_OK);
  for (unsigned cap = 512; cap <= 1024; cap *= 2) {
    lie_loop_options policy;
    lie_loop_options_init(&policy);
    policy.mode = LIE_LOOP_CLOSE_REASONING;
    policy.max_period = cap;
    assert(lie_core_set_loop_policy(c, &policy, NULL) == LIE_OK);
    lie_job *j = submit_with(c, "LONG-TOKEN-LOOP", true, 3400, 0);
    lie_job_info info = consume(j);
    lie_loop_report report;
    lie_loop_report_init(&report);
    assert(lie_job_loop_snapshot(j, &report, NULL) == LIE_OK && info.finish == LIE_FINISH_STOP);
    if (cap == 512) {
      assert(!report.episodes && !info.forced_reasoning_tokens && info.reasoning_tokens == info.output_tokens);
    } else {
      assert(report.episodes == 1 && report.period_tokens == 817 && report.detected_at == 4*817);
      assert(info.forced_reasoning_tokens == strlen("\n</think>\n\n") && info.output_tokens > info.reasoning_tokens);
    }
    lie_job_release(j);
  }
  /* Plain thinking chat. Check the exact physical boundary under AR and MTP. */
  const unsigned pair = strlen("{\"answer\":1}\n{\"answer\":2}");
  for (unsigned enabled = 0; enabled < 2; ++enabled) {
    defaults.close_repeated_reasoning_object = enabled != 0;
    assert(lie_core_set_generation_policy(c, &defaults, NULL) == LIE_OK);
    lie_job *job = submit_with(c, "REPEATED-OBJECT", true, 96, 0);
    lie_job_info result = consume(job);
    assert(result.finish == LIE_FINISH_STOP);
    assert(result.forced_reasoning_tokens == (enabled ? strlen("\n</think>\n\n") : 0));
    assert(result.reasoning_tokens == pair + (enabled ? strlen("\n</think>") : strlen("more words</think>")));
    lie_job_release(job);
  }
  lie_job *short_job = submit_with(c, "REPEATED-OBJECT", true, pair + strlen("\n</think>\n\n"), 0);
  lie_job_info short_result = consume(short_job);
  assert(short_result.finish == LIE_FINISH_LENGTH && !short_result.forced_reasoning_tokens);
  lie_job_release(short_job);
  defaults.close_repeated_reasoning_object = false;
  for (unsigned enabled = 0; enabled < 2; ++enabled) {
    defaults.recover_reasoning_draft_eos = enabled != 0;
    assert(lie_core_set_generation_policy(c, &defaults, NULL) == LIE_OK);
    lie_job *job = submit_with(c, "HIDDEN-OBJECT-EOS", true, 96, 0);
    lie_job_info info = consume(job);
    unsigned draft = strlen("{\"action\":1}");
    unsigned suffix = strlen("\n</think>\n\n");
    assert(info.finish == LIE_FINISH_STOP && info.forced_reasoning_tokens == (enabled ? suffix : 0));
    assert(info.output_tokens == draft + (enabled ? suffix + strlen("Budget answer.") : 0));
    assert(info.reasoning_tokens == draft + (enabled ? strlen("\n</think>") : 0));
    lie_job_release(job);
  }
  /* The separator must leave at least one answer slot. Keep later text and
   * ordinary natural stops, including when they share an MTP burst. */
  const char *texts[] = { "HIDDEN-OBJECT-EOS", "STALE-HIDDEN-OBJECT", "REPEATED-OBJECT" };
  unsigned limits[] = { strlen("{\"action\":1}\n</think>\n\n"), 96, 96 };
  for (size_t i = 0; i < 3; ++i) {
    lie_job *job = submit_with(c, texts[i], true, limits[i], 0);
    lie_job_info info = consume(job);
    assert(info.finish == LIE_FINISH_STOP && !info.forced_reasoning_tokens);
    lie_job_release(job);
  }
  /* Both text-only medium failures stopped in prose. The wider policy must
   * also accept an ordinary final answer and respect the request boundary. */
  defaults.recover_reasoning_draft_eos = false;
  for (unsigned enabled = 0; enabled < 2; ++enabled) {
    defaults.recover_reasoning_eos = enabled != 0;
    assert(lie_core_set_generation_policy(c, &defaults, NULL) == LIE_OK);
    lie_job *job = submit_with(c, "REASONING-UNCLOSED", true, 96, 0);
    lie_job_info info = consume(job);
    unsigned prose = strlen("Unclosed thought 🙂.");
    assert(info.finish == LIE_FINISH_STOP);
    assert(info.forced_reasoning_tokens == (enabled ? strlen("\n</think>\n\n") : 0));
    assert(info.output_tokens == prose + (enabled ? strlen("\n</think>\n\nBudget answer.") : 0));
    lie_job_release(job);
  }
  const struct { const char *prompt; bool thinking; unsigned limit; } leave_stop[] = {
    {"REASONING-CLOSED-EMPTY", true, 96},
    {"REASONING-PARTIAL", true, 96},
    {"EMPTY", true, 96},
    {"REASONING-UNCLOSED", true, strlen("Unclosed thought 🙂.\n</think>\n\n")},
    {"REASONING-UNCLOSED", false, 96},
  };
  for (size_t i = 0; i < sizeof(leave_stop) / sizeof(leave_stop[0]); ++i) {
    lie_job *job = submit_with(c, leave_stop[i].prompt, leave_stop[i].thinking, leave_stop[i].limit, 0);
    lie_job_info info = consume(job);
    assert(info.finish == LIE_FINISH_STOP && !info.forced_reasoning_tokens);
    lie_job_release(job);
  }
  lie_core_stop(c);
  wait_state(c, LIE_STOPPED);
  lie_core_destroy(c);
}
int main(void) {
  fake_decode_delay_ns(0);
  run(false);
  if (LIE_MTP)
    run(true);
  puts("PASS: admission copies, unchanged report output, isolated loop "
       "cancellation, AR/MTP physical usage (CPU only).");
}
