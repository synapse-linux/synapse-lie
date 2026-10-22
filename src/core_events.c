/* SPDX-License-Identifier: MIT */
#include "core_events.h"
#include "lie/output.h"
#include "lie/reasoning.h"
#include "lie/text.h"
#include "output_json.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

struct lie_event_stream {
  lie_job *job;
  lie_flow *flow;
  lie_output_policy policy;
  lie_output_format format;
  const char *schema_json;
  char identity[64];
  lie_utf8_decoder utf8;
  char *scratch, *buffer, *decoded, *thought;
  lie_reasoning_decoder reasoning;
  size_t thought_bytes, answer_bytes;
  bool thinking;
  size_t capacity, bytes, buffer_capacity, limit;
  lie_output_turn turn;
  lie_output_turn preview;
  size_t sent_bytes[LIE_CHAT_MAX_CALLS];
  size_t sent_text;
  bool sent_start[LIE_CHAT_MAX_CALLS];
  lie_output_call fragment;
  size_t call_index;
  lie_flow_event raw;
  uint64_t generation, offset;
  bool tools, borrowed, raw_loan, terminal, text_sent, done, checked;
  const char *failure;
  char preview_error[256];
  lie_job_info final;
};
lie_event_stream *lie_event_stream_create(lie_job *job, lie_flow *flow,
                                          const lie_core_request *r,
                                          unsigned burst,
                                          const char *identity,
                                          const lie_reasoning_format *format) {
  lie_event_stream *s = calloc(1, sizeof(*s));
  if (!s)
    return NULL;
  s->job = job;
  s->flow = flow;
  s->capacity =
      ((size_t)burst * LIE_CORE_TOKEN_BYTES + LIE_STOP_BYTES + 1) * 3 +
      LIE_REASONING_MARKER_BYTES;
  s->thinking = r->kind == LIE_INPUT_MESSAGES &&
                r->chat.reasoning.mode == LIE_THINKING_ON;
  if (!lie_reasoning_decoder_init_format(&s->reasoning, s->thinking, format)) {
    free(s);
    return NULL;
  }
  s->scratch = malloc(s->capacity);
  s->decoded = malloc(s->capacity);
  s->thought = malloc(s->capacity);
  if (!s->scratch || !s->decoded || !s->thought) {
    free(s->scratch);
    free(s->decoded);
    free(s->thought);
    free(s);
    return NULL;
  }
  s->policy =
      (lie_output_policy){r->chat.tools, r->chat.tool_count, r->tool_choice,
                          r->parallel_tool_calls, r->named_tool};
  if (r->chat.require_tool_call && s->policy.choice == LIE_TOOLS_AUTO)
    s->policy.choice = LIE_TOOLS_REQUIRED;
  s->tools = r->chat.tool_count || s->policy.choice != LIE_TOOLS_AUTO;
  s->format = r->format;
  s->schema_json = r->schema_json;
  s->limit = (size_t)r->max_tokens * LIE_CORE_TOKEN_BYTES * 3 + 8;
  snprintf(s->identity, sizeof(s->identity), "%s", identity);
  return s;
}
void lie_event_stream_destroy(lie_event_stream *s) {
  if (!s)
    return;
  if (s->borrowed)
    abort();
  /* A released progress event can still pin the raw loan for its pending
   * derived events. Abandoning that consumer after cancellation must retire
   * this internal loan before the flow is destroyed. */
  if (s->raw_loan && lie_flow_release(s->flow, s->raw.ticket) != LIE_FLOW_OK)
    abort();
  free(s->scratch);
  free(s->decoded);
  free(s->thought);
  free(s->buffer);
  lie_output_turn_clear(&s->turn);
  lie_output_turn_clear(&s->preview);
  free(s);
}
bool lie_event_stream_done(const lie_event_stream *s) { return s && s->done; }
static void notify(lie_event_stream *s) {
  uint64_t one = 1;
  ssize_t n;
  do {
    n = write(lie_flow_fd(s->flow, LIE_FLOW_OUTPUT_READY), &one, sizeof(one));
  } while (n < 0 && errno == EINTR);
  if (n < 0 && errno != EAGAIN)
    abort();
}
static bool append(lie_event_stream *s, const char *p, size_t n) {
  if (n > s->limit - s->bytes)
    return false;
  size_t want = s->bytes + n + 1;
  if (want > s->buffer_capacity) {
    size_t c = s->buffer_capacity ? s->buffer_capacity : 4096;
    while (c < want)
      c *= 2;
    if (c > s->limit + 1)
      c = s->limit + 1;
    char *q = realloc(s->buffer, c);
    if (!q)
      return false;
    s->buffer = q;
    s->buffer_capacity = c;
  }
  memcpy(s->buffer + s->bytes, p, n);
  s->bytes += n;
  s->buffer[s->bytes] = 0;
  return true;
}
static void loan(lie_event_stream *s, lie_event *e) {
  s->borrowed = true;
  e->ticket = (lie_event_ticket){s->job, ++s->generation};
}
static bool pending(const lie_event_stream *s) {
  if (s->thought_bytes || s->answer_bytes)
    return true;
  if (s->preview.count && s->sent_text < s->preview.bytes)
    return true;
  for (size_t i = 0; i < s->preview.count; ++i)
    if (!s->sent_start[i] ||
        s->sent_bytes[i] < s->preview.calls[i].arguments_bytes)
      return true;
  return false;
}
static bool preview(lie_event_stream *s) {
  lie_output_turn next = {0};
  if (!lie_output_preview_checked(&s->policy, s->buffer, s->bytes, s->identity,
                                  &next, s->preview_error))
    return false;
  bool ok =
      next.count >= s->preview.count && next.bytes >= s->sent_text &&
      (!s->sent_text || !memcmp(next.text, s->preview.text, s->sent_text));
  for (size_t i = 0; i < s->preview.count && ok; ++i)
    ok = !strcmp(next.calls[i].id, s->preview.calls[i].id) &&
         !strcmp(next.calls[i].name, s->preview.calls[i].name) &&
         next.calls[i].arguments_bytes >= s->sent_bytes[i] &&
         !memcmp(next.calls[i].arguments_json,
                 s->preview.calls[i].arguments_json, s->sent_bytes[i]);
  if (!ok) {
    lie_output_turn_clear(&next);
    return false;
  }
  lie_output_turn_clear(&s->preview);
  s->preview = next;
  return true;
}
static bool structured_valid(lie_event_stream *s, const char *text,
                             size_t bytes) {
  if (s->format == LIE_FORMAT_TEXT)
    return true;
  oj_node *value = oj_parse(text, bytes),
          *schema = s->schema_json
                        ? oj_parse(s->schema_json, strlen(s->schema_json))
                        : NULL;
  bool ok = value && value->type == OJ_OBJECT &&
            (s->format != LIE_FORMAT_JSON_SCHEMA ||
             (schema && oj_schema_accepts(schema, value)));
  oj_free(value);
  oj_free(schema);
  return ok;
}
lie_flow_status lie_event_stream_release(lie_event_stream *s,
                                         lie_event_ticket t) {
  if (!s || !s->borrowed || t.owner != s->job || t.generation != s->generation)
    return LIE_FLOW_INVALID;
  if (s->raw_loan && !pending(s)) {
    lie_flow_status rc = lie_flow_release(s->flow, s->raw.ticket);
    if (rc != LIE_FLOW_OK)
      return rc;
    s->raw_loan = false;
  }
  s->borrowed = false;
  if (s->terminal || pending(s))
    notify(s);
  return LIE_FLOW_OK;
}
/* Derived output must be drained before borrowing another raw flow event.
 * The borrowed event's backing storage remains owned by this stream until
 * its ticket is released. */
static bool emit_pending_event(lie_event_stream *s, lie_event *e) {
  if (s->thought_bytes) {
    e->kind = LIE_EVENT_REASONING;
    e->text = s->thought;
    e->bytes = s->thought_bytes;
    s->thought_bytes = 0;
    loan(s, e);
    return true;
  }
  if (s->answer_bytes) {
    e->kind = LIE_EVENT_TEXT;
    e->text = s->scratch;
    e->bytes = s->answer_bytes;
    s->answer_bytes = 0;
    loan(s, e);
    return true;
  }
  if (s->preview.count && s->sent_text < s->preview.bytes) {
    e->kind = LIE_EVENT_TEXT;
    e->text = s->preview.text + s->sent_text;
    e->bytes = s->preview.bytes - s->sent_text;
    s->sent_text = s->preview.bytes;
    loan(s, e);
    return true;
  }
  for (size_t i = 0; i < s->preview.count; ++i) {
    lie_output_call *call = &s->preview.calls[i];
    if (!s->sent_start[i]) {
      s->sent_start[i] = true;
      s->fragment = *call;
      s->fragment.arguments_json = "";
      s->fragment.arguments_bytes = 0;
      e->kind = LIE_EVENT_TOOL_START;
      e->call = &s->fragment;
      loan(s, e);
      return true;
    }
    if (s->sent_bytes[i] < call->arguments_bytes) {
      s->fragment = *call;
      s->fragment.arguments_json += s->sent_bytes[i];
      s->fragment.arguments_bytes -= s->sent_bytes[i];
      s->sent_bytes[i] = call->arguments_bytes;
      e->kind = LIE_EVENT_TOOL_ARGUMENT_DELTA;
      e->call = &s->fragment;
      loan(s, e);
      return true;
    }
  }
  return false;
}
lie_flow_status lie_event_stream_next(lie_event_stream *s, lie_event *e) {
  if (!s || !e)
    return LIE_FLOW_INVALID;
  if (s->borrowed)
    return LIE_FLOW_BUSY;
  if (s->done)
    return LIE_FLOW_CLOSED;
  *e = (lie_event){.abi_version = LIE_EVENT_ABI,
                   .struct_bytes = sizeof(*e),
                   .end = LIE_FLOW_ACTIVE,
                   .token_offset = s->offset};
  if (pending(s) && lie_job_semantic_cancelled(s->job)) {
    lie_output_turn_clear(&s->preview);
    s->thought_bytes = s->answer_bytes = 0;
    if (s->raw_loan) {
      lie_flow_status rc = lie_flow_release(s->flow, s->raw.ticket);
      if (rc != LIE_FLOW_OK)
        return rc;
      s->raw_loan = false;
    }
  }
  if (emit_pending_event(s, e))
    return LIE_FLOW_OK;
  if (!s->terminal) {
    lie_flow_status rc = lie_flow_next(s->flow, &s->raw);
    if (rc != LIE_FLOW_OK)
      return rc;
    if (s->raw.end == LIE_FLOW_ACTIVE) {
      s->raw_loan = true;
      size_t n = 0;
      if (!lie_utf8_feed(&s->utf8, (const char *)s->raw.data, s->raw.bytes,
                         false, s->decoded, s->capacity - LIE_REASONING_MARKER_BYTES, &n))
        abort();
      size_t thought = 0, answer = 0;
      if (!lie_reasoning_feed(&s->reasoning, s->decoded, n, false, s->thought,
                              s->scratch, s->capacity, &thought, &answer))
        abort();
      n = answer;
      s->thought_bytes = thought;
      e->tokens = s->raw.tokens;
      e->token_offset = s->raw.token_offset;
      s->offset = s->raw.token_offset + s->raw.tokens;
      bool buffered = (!s->tools && s->format == LIE_FORMAT_TEXT) ||
                      s->failure || append(s, s->scratch, n);
      if (!buffered) {
        s->failure = "semantic_output_limit";
        lie_job_cancel(s->job);
      }
      if (s->tools && !s->failure && !preview(s)) {
        s->failure = *s->preview_error ? s->preview_error
                                      : "invalid_tool_argument_prefix";
        lie_job_cancel(s->job);
      }
      e->kind = s->tools || s->thinking ? LIE_EVENT_PROGRESS : LIE_EVENT_TEXT;
      if (s->thinking && !s->tools)
        s->answer_bytes = n;
      if (!s->tools && !s->thinking) {
        e->text = s->scratch;
        e->bytes = n;
      }
      loan(s, e);
      return LIE_FLOW_OK;
    }
    s->terminal = true;
  }
  if (!s->checked) {
    lie_job_snapshot(s->job, &s->final);
    if (!s->final.retired)
      return LIE_FLOW_WOULD_BLOCK;
    s->checked = true;
    if (s->raw.end == LIE_FLOW_CANCELLED)
      s->final.finish = LIE_FINISH_CANCEL;
    else if (s->raw.end == LIE_FLOW_ERROR &&
             s->final.finish != LIE_FINISH_INVALID)
      s->final.finish = LIE_FINISH_BACKEND;
    if (s->failure) {
      lie_job_semantic_result(s->job, 0, s->failure);
      lie_job_snapshot(s->job, &s->final);
    } else if (s->final.finish == LIE_FINISH_STOP ||
               s->final.finish == LIE_FINISH_LENGTH) {
      size_t n = 0;
      if (!lie_utf8_feed(&s->utf8, "", 0, true, s->decoded,
                         s->capacity - LIE_REASONING_MARKER_BYTES,
                         &n))
        abort();
      size_t thought = 0, answer = 0;
      if (!lie_reasoning_feed(&s->reasoning, s->decoded, n, true, s->thought,
                              s->scratch, s->capacity, &thought, &answer))
        abort();
      n = answer;
      s->thought_bytes = thought;
      if (s->thinking && s->reasoning.active) {
        /* EOS may end a thought-only textual response. Preserve its channel
         * and physical usage; do not turn model output into a client error or
         * invent an answer. Required tools/structured answers still validate. */
        const char *failure = NULL;
        if (s->final.finish == LIE_FINISH_STOP) {
          if (s->policy.choice >= LIE_TOOLS_REQUIRED)
            failure = "required_tool_call_missing";
          else if (s->format != LIE_FORMAT_TEXT)
            failure = "invalid_structured_output";
        }
        lie_job_semantic_result(s->job, 0, failure);
        lie_job_snapshot(s->job, &s->final);
      } else if (s->tools) {
        char error[256] = {0};
        bool valid = append(s, s->scratch, n) &&
                     lie_output_parse(&s->policy, s->buffer, s->bytes,
                                      s->final.finish == LIE_FINISH_STOP,
                                      s->identity, &s->turn, error);
        for (size_t i = 0; i < s->preview.count && valid; ++i)
          if (i >= s->turn.count ||
              strcmp(s->turn.calls[i].id, s->preview.calls[i].id) ||
              strcmp(s->turn.calls[i].name, s->preview.calls[i].name) ||
              s->turn.calls[i].arguments_bytes < s->sent_bytes[i] ||
              memcmp(s->turn.calls[i].arguments_json,
                     s->preview.calls[i].arguments_json, s->sent_bytes[i])) {
            valid = false;
            snprintf(error, sizeof(error), "invalid_tool_argument_prefix");
          }
        if (valid && s->sent_text &&
            (s->turn.bytes < s->sent_text ||
             memcmp(s->turn.text, s->preview.text, s->sent_text))) {
          valid = false;
          snprintf(error, sizeof(error), "invalid_tool_text_prefix");
        }
        if (valid && s->final.finish == LIE_FINISH_STOP &&
            (!s->turn.count || s->turn.bytes) &&
            !structured_valid(s, s->turn.text, s->turn.bytes)) {
          valid = false;
          snprintf(error, sizeof(error), "invalid_structured_output");
        }
        lie_job_semantic_result(
            s->job, valid ? (unsigned)s->turn.count : 0,
            valid ? NULL : (*error ? error : "semantic_output_limit"));
        lie_job_snapshot(s->job, &s->final);
      } else {
        const char *failure = NULL;
        if (s->format != LIE_FORMAT_TEXT &&
            s->final.finish == LIE_FINISH_STOP) {
          bool ok = append(s, s->scratch, n);
          if (!ok || !structured_valid(s, s->buffer, s->bytes))
            failure = "invalid_structured_output";
        }
        lie_job_semantic_result(s->job, 0, failure);
        lie_job_snapshot(s->job, &s->final);
        s->answer_bytes = n;
      }
      if (s->thought_bytes || s->answer_bytes) {
        if (s->thought_bytes) {
          e->kind = LIE_EVENT_REASONING;
          e->text = s->thought;
          e->bytes = s->thought_bytes;
          s->thought_bytes = 0;
        } else {
          e->kind = LIE_EVENT_TEXT;
          e->text = s->scratch;
          e->bytes = s->answer_bytes;
          s->answer_bytes = 0;
        }
        loan(s, e);
        return LIE_FLOW_OK;
      }
    }
  }
  /* A cancellation after the raw terminal but before publishing pending calls
   * still suppresses those calls. A previously borrowed event stays valid. */
  if (!s->failure && lie_job_semantic_cancelled(s->job)) {
    s->final.finish = LIE_FINISH_CANCEL;
    s->final.tool_calls = 0;
    lie_output_turn_clear(&s->turn);
  }
  if (s->final.finish == LIE_FINISH_STOP ||
      s->final.finish == LIE_FINISH_LENGTH) {
    if (s->tools && !s->text_sent) {
      s->text_sent = true;
      if (s->turn.bytes > s->sent_text) {
        e->kind = LIE_EVENT_TEXT;
        e->text = s->turn.text + s->sent_text;
        e->bytes = s->turn.bytes - s->sent_text;
        loan(s, e);
        return LIE_FLOW_OK;
      }
    }
    if (s->call_index < s->turn.count) {
      e->kind = LIE_EVENT_TOOL_CALL;
      e->call = &s->turn.calls[s->call_index++];
      loan(s, e);
      return LIE_FLOW_OK;
    }
  }
  e->kind = LIE_EVENT_TURN_END;
  e->info = s->final;
  e->end = s->final.finish == LIE_FINISH_CANCEL ? LIE_FLOW_CANCELLED
           : s->final.finish == LIE_FINISH_STOP ||
                   s->final.finish == LIE_FINISH_LENGTH
               ? LIE_FLOW_COMPLETE
               : LIE_FLOW_ERROR;
  e->reason = e->end == LIE_FLOW_CANCELLED           ? LIE_TURN_CANCELLED
              : e->end == LIE_FLOW_ERROR             ? LIE_TURN_ERROR
              : s->turn.count                        ? LIE_TURN_TOOL_CALLS
              : s->final.finish == LIE_FINISH_LENGTH ? LIE_TURN_LENGTH
                                                     : LIE_TURN_STOP;
  s->done = true;
  return LIE_FLOW_OK;
}
