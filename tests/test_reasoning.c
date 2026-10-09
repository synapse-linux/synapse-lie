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
  const char *input = "Check </thinX> 🙂.</think>Answer </think> literal.";
  const char *thought = "Check </thinX> 🙂.",
             *answer = "Answer </think> literal.";
  for (size_t split = 0; split <= strlen(input); ++split) {
    lie_reasoning_decoder d;
    lie_reasoning_decoder_init(&d, true);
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
    lie_reasoning_decoder_init(&d, true);
    char t[32] = {0}, a[32] = {0};
    size_t tn = 0, an = 0;
    assert(lie_reasoning_feed(&d, "</think>", length, true, t, a, sizeof(t),
                              &tn, &an));
    assert(d.active && tn == length && !an && !memcmp(t, "</think>", length));
  }
  lie_reasoning_decoder d;
  lie_reasoning_decoder_init(&d, false);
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
    if (mtp) {
      options.mtp_model_path = ":wide-fixture:";
      options.mtp_draft_tokens = 12;
    }
    lie_core *core = lie_core_create(&options);
    assert(core);
    wait_state(core, LIE_READY);
    cancelled_reasoning(core);
    collected(core, mtp != 0);
    lie_core_stop(core);
    wait_state(core, LIE_STOPPED);
    lie_core_destroy(core);
  }
  return 0;
}
