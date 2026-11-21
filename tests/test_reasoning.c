/* SPDX-License-Identifier: MIT */
/* C17 channel, credit, history and physical-ledger fixtures. NOT-INFERENCE. */
#include "fake_executor.h"
#include "lie/reasoning.h"
#include "lie/records.h"
#include <assert.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static void pause_short(void) {
  struct timespec t = {0, 1000000};
  nanosleep(&t, NULL);
}
static void wait_state(lie_core *core, lie_core_state wanted) {
  for (unsigned i = 0; i < 5000; ++i) {
    lie_core_info info;
    lie_core_snapshot(core, &info);
    if (info.state == wanted)
      return;
    pause_short();
  }
  assert(!"core deadline");
}
static void framing(void) {
  const lie_reasoning_format format = {
    .abi_version=LIE_REASONING_FORMAT_ABI, .struct_bytes=sizeof(format),
    .supported=1, .close_marker="</think>", .close_text="</think>"};
  const char *input = "Check </thinX> 🙂.</think>Answer </think> literal.";
  const char *thought = "Check </thinX> 🙂.",
             *answer = "Answer </think> literal.";
  for (size_t split = 0; split <= strlen(input); ++split) {
    lie_reasoning_decoder d;
    assert(lie_reasoning_decoder_init_format(&d, true, &format));
    char t[256] = {0}, a[256] = {0};
    size_t tn = 0, an = 0, x = 0, y = 0;
    assert(
        lie_reasoning_feed(&d, input, split, false, t, a, sizeof(t), &x, &y));
    tn += x;
    an += y;
    assert(lie_reasoning_feed(&d, input + split, strlen(input) - split, true,
                              t + tn, a + an, sizeof(t) - tn - an, &x, &y));
    tn += x;
    an += y;
    assert(!d.active && tn == strlen(thought) && an == strlen(answer));
    assert(!memcmp(t, thought, tn) && !memcmp(a, answer, an));
  }
  for (size_t length = 0; length < 8; ++length) {
    lie_reasoning_decoder d;
    assert(lie_reasoning_decoder_init_format(&d, true, &format));
    char t[32] = {0}, a[32] = {0};
    size_t tn = 0, an = 0;
    assert(lie_reasoning_feed(&d, "</think>", length, true, t, a, sizeof(t),
                              &tn, &an));
    assert(d.active && tn == length && !an && !memcmp(t, "</think>", length));
  }
  lie_reasoning_decoder d;
  assert(lie_reasoning_decoder_init_format(&d, false, NULL));
  char t[32], a[32];
  size_t tn, an;
  assert(
      lie_reasoning_feed(&d, "</think>x", 9, true, t, a, sizeof(t), &tn, &an));
  assert(!tn && an == 9 && !memcmp(a, "</think>x", 9));
}
static lie_core_request request(const char *text, lie_chat_message *message,
                                unsigned budget) {
  lie_core_request r;
  lie_core_request_init(&r);
  *message = (lie_chat_message){LIE_CHAT_USER, text, strlen(text)};
  r.chat.messages = message;
  r.chat.count = 1;
  r.chat.reasoning.mode = LIE_THINKING_ON;
  r.max_tokens = budget;
  return r;
}
static lie_event next_event(lie_job *job) {
  for (unsigned i = 0; i < 10000; ++i) {
    lie_event event;
    lie_flow_status result = lie_job_event_next(job, &event);
    if (result == LIE_FLOW_OK)
      return event;
    assert(result == LIE_FLOW_WOULD_BLOCK);
    pause_short();
    assert(lie_job_event_drain(job) == LIE_FLOW_OK);
  }
  assert(!"semantic event deadline");
  return (lie_event){0};
}
static void cancelled_reasoning(lie_core *core) {
  lie_chat_message message;
  lie_core_request r = request("REASONING", &message, 128);
  lie_job *job = NULL;
  assert(!lie_core_submit(core, &r, &job));
  lie_event event = next_event(job);
  assert(event.kind == LIE_EVENT_PROGRESS && event.tokens);
  assert(lie_job_event_release(job, event.ticket) == LIE_FLOW_OK);
  event = next_event(job);
  assert(event.kind == LIE_EVENT_REASONING && !event.tokens);
  lie_job_cancel(job);
  assert(lie_job_event_release(job, event.ticket) == LIE_FLOW_OK);
  for (unsigned i = 0; i < 100; ++i) {
    event = next_event(job);
    if (event.kind == LIE_EVENT_TURN_END) {
      assert(event.reason == LIE_TURN_CANCELLED);
      break;
    }
    assert(lie_job_event_release(job, event.ticket) == LIE_FLOW_OK);
    assert(i < 99);
  }
  lie_job_release(job);
}
static void collected(lie_core *core, bool mtp) {
  lie_records_options limits = {8, 32u * 1048576, 30};
  lie_records *records = lie_records_create(&limits);
  assert(records);
  const char *names[] = {"REASONING", "REASONING-TOOL", "REASONING-UNCLOSED",
                         "REASONING-PARTIAL", "REASONING",
                         "REASONING-UNCLOSED", "REASONING-UNCLOSED",
                         "REASONING-UNCLOSED", "REASONING-UNCLOSED",
                         "REASONING-UNCLOSED", "REASONING-UNCLOSED"};
  for (unsigned k = 0; k < sizeof(names) / sizeof(*names); ++k) {
    lie_chat_message message;
    lie_core_request r = request(names[k], &message, k == 4 ? 4 : 512);
    lie_chat_tool tool = {"read", "Read",
                          "{\"type\":\"object\",\"properties\":{\"path\":{"
                          "\"type\":\"string\"}},\"required\":[\"path\"]}",
                          "{}"};
    if (k == 1 || k == 4 || k == 5 || k == 6 || k >= 9) {
      r.chat.tools = &tool;
      r.chat.tool_count = 1;
      r.tool_choice = LIE_TOOLS_REQUIRED;
      if (k == 6) {
        r.tool_choice = LIE_TOOLS_NAMED;
        r.named_tool = "read";
      } else if (k >= 9)
        r.tool_choice = k == 9 ? LIE_TOOLS_AUTO : LIE_TOOLS_NONE;
    }
    if (k == 7 || k == 8) {
      r.format = k == 7 ? LIE_FORMAT_JSON_OBJECT : LIE_FORMAT_JSON_SCHEMA;
      if (k == 8)
        r.schema_json = "{\"type\":\"object\"}";
    }
    if (k == 0) {
      r.stop[0] = "STOP";
      r.stop_count = 1;
      r.generation.logprobs = 1;
    }
    char id[32];
    snprintf(id, sizeof(id), "reason_%u", k);
    lie_record *record = lie_records_insert(records, id, 100, &r, 0, false);
    assert(record);
    lie_job *job = NULL;
    assert(!lie_core_submit(core, &r, &job));
    assert(lie_record_attach(record, job));
    bool done = false;
    for (unsigned i = 0; i < 10000 && !done; ++i) {
      assert(lie_record_pump(record));
      lie_record_view v;
      lie_record_snapshot(record, &v);
      done = v.done;
      if (!done)
        pause_short();
    }
    assert(done);
    lie_record_view view;
    lie_record_snapshot(record, &view);
    assert(view.info.reasoning_tokens <= view.info.output_tokens &&
           view.reasoning_bytes);
    if (k >= 5 && k <= 8) {
      assert(view.info.finish == LIE_FINISH_INVALID &&
             view.info.output_invalid &&
             !strcmp(view.info.error, k <= 6 ? "required_tool_call_missing"
                                            : "invalid_structured_output"));
    } else {
      assert(view.info.finish ==
             (k == 4 ? LIE_FINISH_LENGTH : LIE_FINISH_STOP));
      assert(!view.info.output_invalid && view.info.semantic_checked);
      if ((k >= 2 && k <= 3) || k >= 9) {
        assert(!view.bytes && !view.call_count && !view.info.error[0]);
        assert(view.info.reasoning_tokens == view.info.output_tokens);
      }
      if (k == 0) {
        assert(!strcmp(view.text, "Final answer.") &&
               strstr(view.reasoning_content, "STOP") &&
               strstr(view.reasoning_content, "<tool_call>"));
        assert(view.info.reasoning_tokens ==
               strlen(view.reasoning_content) + 8);
      }
      if (k == 1) {
        assert(view.call_count == 1 && !strcmp(view.calls[0].name, "read") &&
               !view.bytes);
      }
      if (k == 4) {
        assert(!view.call_count && !view.bytes &&
               !strcmp(view.reasoning_content, "Chec") &&
               view.info.reasoning_tokens == 4);
      }
      lie_core_request history;
      void *storage = NULL;
      assert(lie_record_history(record, &history, &storage));
      assert(history.chat.details[history.chat.count - 1].reasoning_content);
      assert(!strcmp(
          history.chat.details[history.chat.count - 1].reasoning_content,
          view.reasoning_content));
      free(storage);
    }
    size_t replayed = 0;
    for (size_t i = 0; i < lie_record_event_count(record); ++i) {
      lie_event e;
      assert(lie_record_replay(record, i, &e));
      if (e.kind == LIE_EVENT_REASONING) {
        assert(!e.tokens);
        replayed += e.bytes;
      }
    }
    assert(replayed == view.reasoning_bytes);
    assert(lie_records_delete(records, id));
    lie_record_release(record);
  }
  /* Structured answer validation applies after the reasoning close marker. */
  lie_chat_message message;
  lie_core_request r = request("REASONING", &message, 128);
  r.format = LIE_FORMAT_JSON_OBJECT;
  lie_record *record = lie_records_insert(records, "json", 100, &r, 0, false);
  assert(record);
  lie_job *job = NULL;
  assert(!lie_core_submit(core, &r, &job) && lie_record_attach(record, job));
  for (unsigned i = 0; i < 10000; ++i) {
    assert(lie_record_pump(record));
    lie_record_view v;
    lie_record_snapshot(record, &v);
    if (v.done) {
      assert(v.info.finish == LIE_FINISH_STOP &&
             !strcmp(v.text, "{\"ok\":true}") &&
             !strcmp(v.reasoning_content, "Check constraints."));
      break;
    }
    assert(i < 9999);
    pause_short();
  }
  assert(lie_records_delete(records, "json"));
  lie_record_release(record);
  lie_records_destroy(records);
  (void)mtp;
}
static lie_job_info budget_result(lie_core *core, unsigned budget, unsigned output,
                                  bool json, bool override, const char *expected) {
  lie_chat_message message;
  lie_core_request r = request("REASONING", &message, output);
  r.chat.reasoning.budget_tokens = budget;
  r.chat.reasoning.budget_set = override;
  r.generation.logprobs = !json;
  if (json) r.format = LIE_FORMAT_JSON_OBJECT;
  lie_job *job = NULL;
  assert(!lie_core_submit(core, &r, &job));
  char answer[256] = {0}; size_t bytes = 0;
  for (;;) {
    lie_event event = next_event(job);
    if (event.kind == LIE_EVENT_TURN_END) break;
    if (event.kind == LIE_EVENT_TEXT) {
      assert(event.bytes < sizeof(answer) - bytes);
      memcpy(answer + bytes, event.text, event.bytes); bytes += event.bytes;
    }
    if (event.tokens) {
      lie_flow_status credit = lie_job_event_request(job, event.tokens);
      assert(credit == LIE_FLOW_OK || credit == LIE_FLOW_CLOSED);
    }
    assert(lie_job_event_release(job, event.ticket) == LIE_FLOW_OK);
  }
  lie_job_info info; lie_job_snapshot(job, &info);
  if (expected) {
    assert(info.finish == LIE_FINISH_STOP && !strcmp(answer, expected));
    if (info.forced_reasoning_tokens) {
      assert(info.forced_reasoning_tokens == 8 && info.reasoning_tokens == info.reasoning_token_limit);
      int32_t ids[512]; size_t count = 0;
      assert(lie_job_output_tokens(job, ids, 512, &count) == LIE_OK);
      assert(count == info.output_tokens);
      for (size_t i = 0; i < 8; ++i) {
        unsigned at = info.reasoning_token_limit - 8 + (unsigned)i;
        assert(ids[at] == 128 + "</think>"[i]);
        if (!json) { lie_token_logprobs lp; assert(lie_job_logprob(job, at, &lp) == LIE_OK);
          assert(lp.reasoning && lp.token.logprob == 0); }
      }
    }
  } else {
    assert(info.finish == LIE_FINISH_INVALID && !info.output_tokens);
    assert(!strcmp(info.error, "reasoning_budget_requires_close_and_answer_room"));
  }
  lie_job_release(job); return info;
}
static void budgets(lie_core *core) {
  lie_job_info info = budget_result(core, 12, 128, false, true, "Budget answer.");
  assert(info.forced_reasoning_tokens == 8 && info.reasoning_tokens == 12);
  info = budget_result(core, 8, 128, true, true, "{\"ok\":true}");
  assert(info.forced_reasoning_tokens == 8 && info.reasoning_tokens == 8);
  info = budget_result(core, 120, 128, false, true, "Final answer.");
  assert(!info.forced_reasoning_tokens);
  (void)budget_result(core, 7, 128, false, true, NULL);
  (void)budget_result(core, 128, 128, false, true, NULL);
  lie_generation_policy p; lie_generation_policy_init(&p);
  p.reasoning.mode = LIE_THINKING_ON; p.reasoning.budget_tokens = 12;
  assert(lie_core_set_generation_policy(core, &p, NULL) == LIE_OK);
  info = budget_result(core, 0, 128, true, false, "{\"ok\":true}");
  assert(info.reasoning_token_limit == 12 && info.forced_reasoning_tokens == 8);
  info = budget_result(core, 0, 128, false, true, "Final answer.");
  assert(!info.reasoning_token_limit && !info.forced_reasoning_tokens);
  lie_core_info total; lie_core_snapshot(core, &total);
  assert(total.forced_reasoning_tokens == 24);
  assert(total.reasoning_only_stops >= 2 && total.length_in_reasoning >= 1);
}
static void inherited_budget_limits(lie_core *core, unsigned close_count){
  lie_generation_policy p;lie_generation_policy_init(&p);
  p.reasoning.mode=LIE_THINKING_ON;
  const unsigned caps[]={close_count-1,close_count,64};
  const unsigned limits[]={1,close_count-1,close_count,close_count+1,16};
  for(size_t cap=0;cap<sizeof(caps)/sizeof(*caps);++cap){
  p.reasoning.budget_tokens=caps[cap];
  assert(lie_core_set_generation_policy(core,&p,NULL)==LIE_OK);
  for(size_t k=0;k<sizeof(limits)/sizeof(*limits);++k){
    lie_chat_message message;lie_core_request r=request("REASONING",&message,limits[k]);
    lie_job *job=NULL;assert(!lie_core_submit(core,&r,&job));
    for(;;){lie_event event=next_event(job);if(event.kind==LIE_EVENT_TURN_END)break;
      if(event.tokens){lie_flow_status rc=lie_job_event_request(job,event.tokens);assert(rc==LIE_FLOW_OK||rc==LIE_FLOW_CLOSED);}
      assert(lie_job_event_release(job,event.ticket)==LIE_FLOW_OK);
    }
    lie_job_info i;lie_job_snapshot(job,&i);
    assert(i.finish==LIE_FINISH_LENGTH&&!i.error[0]&&i.output_tokens==limits[k]);
    unsigned expected=caps[cap]<limits[k]?caps[cap]:limits[k]-1;
    if(expected<close_count)expected=0;
    assert(i.reasoning_token_limit==expected);
    assert(i.forced_reasoning_tokens==(expected?close_count:0));
    lie_job_release(job);
  }
  }
}
static void answer_reserve(lie_core *core) {
  lie_generation_policy p;
  lie_generation_policy_init(&p);
  p.reasoning.mode = LIE_THINKING_ON;
  p.reasoning_answer_reserve = 20;
  assert(lie_core_set_generation_policy(core, &p, NULL) == LIE_OK);
  lie_job_info i = budget_result(core, 0, 32, true, false, "{\"ok\":true}");
  assert(i.reasoning_token_limit == 12 && i.forced_reasoning_tokens == 8);

  i = budget_result(core, 0, 0, true, false, "{\"ok\":true}");
  assert(i.output_token_limit == 4096 - i.prompt_tokens);
  assert(i.reasoning_token_limit == i.output_token_limit - 20 && !i.forced_reasoning_tokens);
  p.reasoning_answer_reserve = i.output_token_limit - 12;
  assert(lie_core_set_generation_policy(core, &p, NULL) == LIE_OK);
  i = budget_result(core, 0, 0, true, false, "{\"ok\":true}");
  assert(i.reasoning_token_limit == 12 && i.forced_reasoning_tokens == 8);

  /* Oversized reserves can still leave room for the close on a short request. */
  i = budget_result(core, 0, 32, true, false, "{\"ok\":true}");
  assert(i.reasoning_token_limit == 8 && i.forced_reasoning_tokens == 8);

  /* A caller can set a different cap or explicitly request unlimited reasoning. */
  i = budget_result(core, 8, 32, true, true, "{\"ok\":true}");
  assert(i.reasoning_token_limit == 8);
  i = budget_result(core, 0, 128, false, true, "Final answer.");
  assert(!i.reasoning_token_limit && !i.forced_reasoning_tokens);

  p.reasoning.budget_tokens = 10;
  p.reasoning_answer_reserve = 20;
  assert(lie_core_set_generation_policy(core, &p, NULL) == LIE_OK);
  i = budget_result(core, 0, 32, true, false, "{\"ok\":true}");
  assert(i.reasoning_token_limit == 10);
}

static void budget_lifetimes(lie_core *core) {
  lie_chat_message message;
  lie_core_request r = request("REASONING", &message, 128);
  r.chat.reasoning.budget_tokens = 8;
  r.chat.reasoning.budget_set = 1;
  lie_job *job = NULL;
  fake_barrier_arm();
  assert(!lie_core_submit(core, &r, &job));
  fake_barrier_wait(); /* First forced closing token is inside decode. */
  lie_job_cancel(job);
  fake_barrier_release();
  for (;;) {
    lie_event e = next_event(job);
    if (e.kind == LIE_EVENT_TURN_END) {
      assert(e.reason == LIE_TURN_CANCELLED);
      break;
    }
    assert(lie_job_event_release(job, e.ticket) == LIE_FLOW_OK);
  }
  lie_job_release(job);
  (void)budget_result(core, 8, 128, true, true, "{\"ok\":true}");

  /* A stalled consumer holds its reasoning bytes while another slot runs.
   * Changing the core policy must not change this already admitted job. */
  r.chat.reasoning.budget_tokens = 12;
  job = NULL;
  assert(!lie_core_submit(core, &r, &job));
  lie_event held;
  do {
    held = next_event(job);
    assert(held.kind != LIE_EVENT_TURN_END);
    if (held.kind != LIE_EVENT_REASONING)
      assert(lie_job_event_release(job, held.ticket) == LIE_FLOW_OK);
  } while (held.kind != LIE_EVENT_REASONING);
  char copy[256]; assert(held.bytes <= sizeof(copy));
  memcpy(copy, held.text, held.bytes);
  lie_generation_policy p; lie_generation_policy_init(&p);
  p.reasoning.mode = LIE_THINKING_ON;
  p.reasoning.budget_tokens = 20;
  assert(lie_core_set_generation_policy(core, &p, NULL) == LIE_OK);
  (void)budget_result(core, 8, 128, true, true, "{\"ok\":true}");
  assert(!memcmp(copy, held.text, held.bytes));
  assert(lie_job_event_release(job, held.ticket) == LIE_FLOW_OK);
  assert(lie_job_event_request(job, 128) == LIE_FLOW_OK);
  for (;;) {
    lie_event e = next_event(job);
    if (e.kind == LIE_EVENT_TURN_END) {
      assert(e.reason == LIE_TURN_STOP && e.info.reasoning_token_limit == 12);
      assert(e.info.reasoning_tokens == 12 && e.info.forced_reasoning_tokens == 8);
      break;
    }
    assert(lie_job_event_release(job, e.ticket) == LIE_FLOW_OK);
  }
  lie_job_release(job);
}
/* Closing the reasoning frame does not finish the provider's declared
 * sequence: its trailing separator still needs real accepted decode steps. */
static lie_job_info suffix_result(lie_core *core, unsigned budget, bool json) {
  static const char close[] = "\n</think>\n\n";
  lie_chat_message message;
  lie_core_request r = request("REASONING", &message, 128);
  r.chat.reasoning.budget_tokens = budget;
  r.chat.reasoning.budget_set = 1;
  r.generation.logprobs = !json;
  if (json) r.format = LIE_FORMAT_JSON_OBJECT;
  lie_job *job = NULL;
  assert(!lie_core_submit(core, &r, &job));
  char answer[256] = {0};
  size_t bytes = 0;
  for (;;) {
    lie_event e = next_event(job);
    if (e.kind == LIE_EVENT_TURN_END) break;
    if (e.kind == LIE_EVENT_TEXT) {
      assert(e.bytes < sizeof(answer) - bytes);
      memcpy(answer + bytes, e.text, e.bytes);
      bytes += e.bytes;
    }
    if (e.tokens) {
      lie_flow_status credit = lie_job_event_request(job, e.tokens);
      assert(credit == LIE_FLOW_OK || credit == LIE_FLOW_CLOSED);
    }
    assert(lie_job_event_release(job, e.ticket) == LIE_FLOW_OK);
  }
  lie_job_info info;
  lie_job_snapshot(job, &info);
  assert(info.finish == LIE_FINISH_STOP);
  assert(info.forced_reasoning_tokens == sizeof(close) - 1);
  assert(info.reasoning_tokens == budget - 2);
  assert(!strcmp(answer, json ? "\n\n{\"ok\":true}" : "\n\nBudget answer."));
  int32_t ids[128]; size_t count = 0;
  assert(lie_job_output_tokens(job, ids, 128, &count) == LIE_OK);
  assert(count == info.output_tokens);
  unsigned start = budget - (sizeof(close) - 1);
  for (size_t i = 0; i < sizeof(close) - 1; ++i) {
    unsigned at = start + (unsigned)i;
    assert(ids[at] == 128 + close[i]);
    if (!json) {
      lie_token_logprobs lp;
      assert(lie_job_logprob(job, at, &lp) == LIE_OK);
      assert(lp.reasoning == (i < sizeof(close) - 3));
      assert(lp.token.logprob == 0);
    }
  }
  lie_job_release(job);
  return info;
}
static void suffix_credits_and_cancel(lie_core *core, bool cancel) {
  lie_chat_message message;
  lie_core_request r = request("REASONING", &message, 128);
  r.chat.reasoning.budget_tokens = 11;
  r.chat.reasoning.budget_set = 1;
  lie_job *job = NULL;
  assert(!lie_core_submit(core, &r, &job));
  /* Nine accepted bytes reach the end of </think>, with no tail credit. */
  assert(lie_job_event_request(job, 9 - LIE_OUTPUT_SLOTS) == LIE_FLOW_OK);
  unsigned tokens = 0;
  while (tokens < 9) {
    lie_event e = next_event(job);
    assert(e.kind != LIE_EVENT_TURN_END);
    tokens += e.tokens;
    assert(lie_job_event_release(job, e.ticket) == LIE_FLOW_OK);
  }
  lie_job_info stalled;
  lie_job_snapshot(job, &stalled);
  assert(stalled.output_tokens == 9 && stalled.forced_reasoning_tokens == 9);
  /* A paused suffix does not occupy the owner's other active slot. */
  (void)budget_result(core, 120, 128, false, true, "Final answer.");
  lie_job_snapshot(job, &stalled);
  assert(stalled.output_tokens == 9 && stalled.forced_reasoning_tokens == 9);
  if (cancel) {
    lie_job_cancel(job);
  } else {
    assert(lie_job_event_request(job, 2) == LIE_FLOW_OK);
    char suffix[2]; size_t bytes = 0;
    while (tokens < 11 || bytes < sizeof(suffix)) {
      lie_event e = next_event(job);
      assert(e.kind != LIE_EVENT_TURN_END);
      tokens += e.tokens;
      if (e.kind == LIE_EVENT_TEXT) {
        assert(e.bytes <= sizeof(suffix) - bytes);
        memcpy(suffix + bytes, e.text, e.bytes); bytes += e.bytes;
      }
      assert(lie_job_event_release(job, e.ticket) == LIE_FLOW_OK);
    }
    assert(!memcmp(suffix, "\n\n", sizeof(suffix)));
    lie_job_snapshot(job, &stalled);
    assert(stalled.output_tokens == 11 && stalled.forced_reasoning_tokens == 11);
    assert(stalled.reasoning_tokens == 9);
    assert(lie_job_event_request(job, 128) == LIE_FLOW_OK);
  }
  for (;;) {
    lie_event e = next_event(job);
    if (e.kind == LIE_EVENT_TURN_END) {
      assert(e.reason == (cancel ? LIE_TURN_CANCELLED : LIE_TURN_STOP));
      assert(e.info.forced_reasoning_tokens == (cancel ? 9 : 11));
      assert(e.info.reasoning_tokens == 9);
      break;
    }
    assert(lie_job_event_release(job, e.ticket) == LIE_FLOW_OK);
  }
  lie_job_release(job);
}
static void complete_suffix(lie_core_options options) {
  options.model_path = ":fixture-reasoning-suffix:";
  options.prefix_cache_bytes = 1048576;
  options.cache_policy.min_tokens = 1;
  lie_core *core = lie_core_create(&options);
  assert(core);
  wait_state(core, LIE_READY);
  lie_job_info cold = suffix_result(core, 16, false);
  lie_job_info hot = suffix_result(core, 16, false);
  assert(!cold.cached_tokens && hot.cached_tokens);
  assert(cold.output_tokens == hot.output_tokens);
  assert(cold.reasoning_tokens == hot.reasoning_tokens);
  (void)suffix_result(core, 11, true);
  (void)budget_result(core, 120, 128, false, true, "Final answer.");
  (void)budget_result(core, 10, 128, false, true, NULL);
  suffix_credits_and_cancel(core, true);
  suffix_credits_and_cancel(core, false);
  inherited_budget_limits(core, 11);
  lie_core_stop(core);
  wait_state(core, LIE_STOPPED);
  lie_core_destroy(core);
}
int main(void) {
  framing();
  for (unsigned mtp = 0; mtp < 2; ++mtp) {
#if !LIE_MTP
    if (mtp)
      continue;
#endif
    lie_core_options options;
    lie_core_options_init(&options);
    options.model_path = ":fixture:";
    options.context = 4096;
    options.chunk = 64;
    options.prefix_cache_bytes = 0;
    options.max_active = 2;
    if (mtp) {
      options.mtp_model_path = ":wide-fixture:";
      options.mtp_draft_tokens = 12;
    }
    lie_core *core = lie_core_create(&options);
    assert(core);
    wait_state(core, LIE_READY);
    cancelled_reasoning(core);
    collected(core, mtp != 0);
    budgets(core);
    inherited_budget_limits(core, 8);
    answer_reserve(core);
    budget_lifetimes(core);
    lie_core_stop(core);
    wait_state(core, LIE_STOPPED);
    lie_core_destroy(core);
    /* Reusing a prepared prefix must retain the same forced output IDs and
     * accepted-token accounting. Synthetic state only, not numerical parity. */
    options.prefix_cache_bytes = 1048576;
    options.cache_policy.min_tokens = 1;
    core = lie_core_create(&options);
    assert(core);
    wait_state(core, LIE_READY);
    lie_job_info cold = budget_result(core, 12, 128, false, true, "Budget answer.");
    lie_job_info hot = budget_result(core, 12, 128, false, true, "Budget answer.");
    assert(!cold.cached_tokens && hot.cached_tokens);
    assert(cold.output_tokens == hot.output_tokens && cold.reasoning_tokens == hot.reasoning_tokens);
    lie_core_stop(core);
    wait_state(core, LIE_STOPPED);
    lie_core_destroy(core);
    complete_suffix(options);
  }
  return 0;
}
