/* SPDX-License-Identifier: MIT */
/* Model-neutral format/channel fixtures only. No weights or GPU inference. */
#include "fake_executor.h"
#include "lie/core.h"
#include "lie/events.h"
#include "lie/reasoning.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static lie_reasoning_format format(const char *marker, const char *close) {
  lie_reasoning_format f;
  lie_reasoning_format_init(&f);
  f.supported = 1;
  assert(strlen(marker) < sizeof(f.close_marker));
  assert(strlen(close) < sizeof(f.close_text));
  strcpy(f.close_marker, marker);
  strcpy(f.close_text, close);
  assert(lie_reasoning_format_valid(&f));
  return f;
}
static void stream(const char *marker) {
  const char *thought = "Literal </think>, partial [[/rea and UTF-8 🙂: ";
  char input[1024], answer[256];
  snprintf(answer, sizeof(answer), "Answer contains %s literally.", marker);
  snprintf(input, sizeof(input), "%s%s%s", thought, marker, answer);
  lie_reasoning_format f = format(marker, marker);
  for (size_t split = 0; split <= strlen(input); ++split) {
    lie_reasoning_decoder d;
    assert(lie_reasoning_decoder_init_format(&d, true, &f));
    /* No borrowed descriptor storage survives initialization. */
    lie_reasoning_format saved = f;
    memset(&f, 0, sizeof(f));
    char t[1024] = {0}, a[1024] = {0};
    size_t tn, an, t2, a2;
    assert(lie_reasoning_feed(&d, input, split, false, t, a, sizeof(t), &tn, &an));
    assert(lie_reasoning_feed(&d, input + split, strlen(input) - split, true,
      t + tn, a + an, sizeof(t) - tn - an, &t2, &a2));
    assert(!d.active && tn + t2 == strlen(thought) && an + a2 == strlen(answer));
    assert(!memcmp(t, thought, tn + t2) && !memcmp(a, answer, an + a2));
    f = saved;
  }
  lie_reasoning_decoder d;
  assert(lie_reasoning_decoder_init_format(&d, true, &f));
  char t[1024] = {0}, a[1024] = {0};
  size_t tn = 0, an = 0;
  for (size_t i = 0; i < strlen(input); ++i) {
    size_t x, y;
    assert(lie_reasoning_feed(&d, input + i, 1, i + 1 == strlen(input),
      t + tn, a + an, sizeof(t) - tn - an, &x, &y));
    tn += x; an += y;
  }
  assert(!d.active && !strcmp(t, thought) && !strcmp(a, answer));
  for (size_t n = 0; n < strlen(marker); ++n) {
    assert(lie_reasoning_decoder_init_format(&d, true, &f));
    assert(lie_reasoning_feed(&d, marker, n, true, t, a, sizeof(t), &tn, &an));
    assert(d.active && !an && tn == n && !memcmp(t, marker, n));
  }
  assert(lie_reasoning_decoder_init_format(&d, false, NULL));
  assert(lie_reasoning_feed(&d, input, strlen(input), true, t, a, sizeof(t), &tn, &an));
  assert(!tn && an == strlen(input) && !memcmp(a, input, an));
}
static void refusals(void) {
  lie_reasoning_format f = format("</analysis>", "\n</analysis>\n\n");
  lie_reasoning_decoder d, saved;
  assert(lie_reasoning_decoder_init_format(&d, true, &f));
  for (unsigned n = 0; n < 8; ++n) {
    lie_reasoning_format bad = f;
    switch (n) {
    case 0: bad.abi_version = 0; break;
    case 1: --bad.struct_bytes; break;
    case 2: bad.supported = 2; break;
    case 3: bad.close_marker[0] = 0; break;
    case 4: memset(bad.close_marker, 'x', sizeof(bad.close_marker)); break;
    case 5: strcpy(bad.close_text, "</different>"); break;
    case 6: bad.open_text[0] = (char)0xff; break;
    default: bad.supported = 0; break;
    }
    memcpy(&saved, &d, sizeof(d));
    assert(!lie_reasoning_format_valid(&bad));
    assert(!lie_reasoning_decoder_init_format(&d, true, &bad));
    assert(!memcmp(&d, &saved, sizeof(d)));
  }
  f.close_text[0] = 0; /* A safe force sequence is optional. */
  assert(lie_reasoning_format_valid(&f));
  assert(lie_reasoning_decoder_init_format(&d, true, &f));
  size_t tn = 123, an = 456;
  char t[32], a[32];
  memcpy(&saved, &d, sizeof(d));
  assert(!lie_reasoning_feed(&d, "x", 1, false, t, a, strlen(f.close_marker), &tn, &an));
  assert(tn == 123 && an == 456 && !memcmp(&d, &saved, sizeof(d)));
  lie_reasoning_format_init(&f);
  assert(lie_reasoning_format_valid(&f));
  assert(!lie_reasoning_decoder_init_format(&d, true, &f));
  assert(lie_reasoning_decoder_init_format(&d, false, &f));
}
static void pause_short(void) { struct timespec t = {0, 1000000}; nanosleep(&t, NULL); }
static void state(lie_core *c, lie_core_state want) {
  for (unsigned n = 0; n < 5000; ++n) {
    lie_core_info i; lie_core_snapshot(c, &i);
    if (i.state == want) return;
    pause_short();
  }
  assert(!"core state timeout");
}
static void stop(lie_core *c) { lie_core_stop(c); state(c, LIE_STOPPED); lie_core_destroy(c); }
typedef struct {
  char thought[1024], answer[1024]; size_t tn, an;
  lie_job_info info;
} output;
static output collect(lie_job *j) {
  output o = {0};
  for (unsigned n = 0; n < 10000; ++n) {
    lie_event e;
    lie_flow_status rc = lie_job_event_next(j, &e);
    if (rc == LIE_FLOW_WOULD_BLOCK) { pause_short(); continue; }
    assert(rc == LIE_FLOW_OK);
    if (e.kind == LIE_EVENT_TURN_END) {
      lie_job_snapshot(j, &o.info);
      return o;
    }
    if (e.kind == LIE_EVENT_REASONING) {
      assert(o.tn + e.bytes < sizeof(o.thought));
      memcpy(o.thought + o.tn, e.text, e.bytes); o.tn += e.bytes;
    } else if (e.kind == LIE_EVENT_TEXT) {
      assert(o.an + e.bytes < sizeof(o.answer));
      memcpy(o.answer + o.an, e.text, e.bytes); o.an += e.bytes;
    }
    assert(lie_job_event_release(j, e.ticket) == LIE_FLOW_OK);
    if (e.tokens) {
      rc = lie_job_event_request(j, e.tokens);
      assert(rc == LIE_FLOW_OK || rc == LIE_FLOW_CLOSED);
    }
  }
  assert(!"event timeout");
  return o;
}
static lie_core_request request(lie_chat_message *m, const char *text, unsigned budget) {
  lie_core_request r; lie_core_request_init(&r);
  *m = (lie_chat_message){LIE_CHAT_USER, text, strlen(text)};
  r.chat.messages = m; r.chat.count = 1; r.max_tokens = 256;
  r.chat.reasoning.mode = LIE_THINKING_ON;
  r.chat.reasoning.budget_set = 1; r.chat.reasoning.budget_tokens = budget;
  return r;
}
static void core_formats(void) {
  for (unsigned mtp = 0; mtp < 2; ++mtp) {
#if !LIE_MTP
    if (mtp) continue;
#endif
    lie_core_options opt; lie_core_options_init(&opt);
    opt.model_path = ":fixture-reasoning-alt:"; opt.context = 4096; opt.chunk = 64;
    opt.max_active = 2; opt.prefix_cache_bytes = 1048576; opt.cache_policy.min_tokens = 1;
    if (mtp) { opt.mtp_model_path = ":wide-fixture:"; opt.mtp_draft_tokens = 12; }
    lie_core *c = lie_core_create(&opt); assert(c); state(c, LIE_READY);
    for (unsigned hot = 0; hot < 2; ++hot) {
      lie_chat_message m; lie_core_request r = request(&m, "REASONING", 0);
      lie_job *j = NULL; assert(!lie_core_submit(c, &r, &j));
      output o = collect(j);
      assert(o.info.finish == LIE_FINISH_STOP && !o.info.error[0]);
      assert(!strcmp(o.thought, "Check </think> literally."));
      assert(!strcmp(o.answer, "Final answer."));
      assert(o.info.reasoning_tokens == strlen(o.thought) + strlen("[[/reason]]"));
      assert(!hot || o.info.cached_tokens);
      lie_job_release(j);
    }
    for (unsigned structured = 0; structured < 2; ++structured) {
      lie_chat_message m; lie_core_request r = request(&m, "TOKEN-LOOP", 24);
      r.format = structured ? LIE_FORMAT_JSON_OBJECT : LIE_FORMAT_TEXT;
      lie_job *j = NULL; assert(!lie_core_submit(c, &r, &j));
      output o = collect(j);
      assert(o.info.finish == LIE_FINISH_STOP && !o.info.error[0]);
      assert(o.info.forced_reasoning_tokens == strlen("\n[[/reason]]\n\n"));
      assert(o.info.reasoning_tokens == 22 && o.info.reasoning_token_limit == 24);
      assert(!strcmp(o.answer, structured ? "\n\n{\"ok\":true}" : "\n\nBudget answer."));
      lie_job_release(j);
    }
    stop(c);
  }
  lie_core_options opt; lie_core_options_init(&opt);
  opt.context = 4096; opt.chunk = 64; opt.prefix_cache_bytes = 0;
  opt.model_path = ":fixture-reasoning-none:";
  lie_core *c = lie_core_create(&opt); assert(c); state(c, LIE_READY);
  lie_chat_message m; lie_core_request r = request(&m, "REASONING", 0);
  fake_calls before = fake_calls_snapshot(); lie_job *j = NULL;
  assert(lie_core_submit(c, &r, &j) == 3 && !j && fake_calls_snapshot().create == before.create);
  r.chat.reasoning.mode = LIE_THINKING_OFF;
  assert(!lie_core_submit(c, &r, &j)); output o = collect(j);
  assert(!o.tn && strstr(o.answer, "</think>")); lie_job_release(j); stop(c);
  opt.model_path = ":fixture-reasoning-invalid:";
  c = lie_core_create(&opt); assert(c); state(c, LIE_FAILED); stop(c);
  opt.model_path = ":fixture-reasoning-mismatch:";
  c = lie_core_create(&opt); assert(c); state(c, LIE_READY);
  before = fake_calls_snapshot(); r = request(&m, "TOKEN-LOOP", 24); j = NULL;
  assert(!lie_core_submit(c, &r, &j)); o = collect(j);
  assert(o.info.finish == LIE_FINISH_INVALID);
  assert(!strcmp(o.info.error, "model_reasoning_close_format_mismatch"));
  fake_calls calls = fake_calls_snapshot();
  assert(calls.create == before.create && calls.prefill == before.prefill && calls.decode == before.decode);
  lie_job_release(j); stop(c);
}
int main(void) {
  stream("[[/reason]]"); stream("<analysis:end>"); stream("«fin🧠»"); stream("ababaca");
  char maximum[LIE_REASONING_MARKER_BYTES + 1];
  memset(maximum, 'a', sizeof(maximum) - 1); maximum[sizeof(maximum) - 2] = 'Z';
  maximum[sizeof(maximum) - 1] = 0; stream(maximum);
  refusals(); core_formats();
  puts("Model-declared reasoning: byte splits, ownership, AR/MTP, cache, refusal; HOST_NOT_INFERENCE");
}
