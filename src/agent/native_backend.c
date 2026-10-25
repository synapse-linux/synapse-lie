/* SPDX-License-Identifier: MIT */
#include "native_backend.h"
#include "lie/events.h"
#include "lie/worker.h"
#include <errno.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { char *text; size_t bytes; } text_buffer;
typedef struct {
  lie_core *core;
  char *model;
  lie_chat_request *request;
  lie_job *job;
  lie_event core_event;
  lie_job_info final;
  lie_turn_reason reason;
  text_buffer text, reasoning;
  json_object *calls, *ready;
  const char *wire;
  lie_agent_event_kind kind;
  lie_agent_backend_event held;
  uint64_t operation, sequence;
  size_t output_bytes;
  unsigned terminal_stage;
  bool active, loan, core_loan, failed, cancelled, submitted, events_unavailable;
  char error[256];
} native_backend;

static void fail(native_backend *n, const char *message) {
  if (!n->failed) snprintf(n->error, sizeof(n->error), "%s", message);
  n->failed = true;
  if (n->job) lie_job_cancel(n->job);
}

static void free_request(native_backend *n) {
  if (n->request) { lie_chat_free(n->request); free(n->request); n->request = NULL; }
}

static void reset(native_backend *n) {
  free_request(n);
  free(n->text.text); free(n->reasoning.text);
  n->text = (text_buffer){0}; n->reasoning = (text_buffer){0};
  json_object_put(n->calls); n->calls = NULL;
  n->output_bytes = 0; n->terminal_stage = 0;
  n->failed = n->cancelled = n->submitted = n->events_unavailable = false;
  n->error[0] = 0; n->final = (lie_job_info){0};
}

static bool output_budget(native_backend *n, size_t bytes) {
  if (bytes > LA_MESSAGE_LIMIT - n->output_bytes) {
    fail(n, "Aggregate native output exceeds the message limit"); return false;
  }
  n->output_bytes += bytes;
  return true;
}

static bool append(native_backend *n, text_buffer *b, const char *text, size_t bytes) {
  if (!text || memchr(text, 0, bytes) || !output_budget(n, bytes)) {
    fail(n, "Invalid native text output"); return false;
  }
  char *next = realloc(b->text, b->bytes + bytes + 1);
  if (!next) { fail(n, "Cannot allocate native output"); return false; }
  b->text = next;
  memcpy(b->text + b->bytes, text, bytes); b->bytes += bytes;
  b->text[b->bytes] = 0;
  return true;
}

static bool put_event(native_backend *n, lie_agent_event_kind kind, json_object *owned) {
  size_t bytes = 0;
  const char *wire = owned ? json_object_to_json_string_length(owned, JSON_C_TO_STRING_PLAIN, &bytes) : NULL;
  if (!wire || bytes > LA_MESSAGE_LIMIT) {
    json_object_put(owned); fail(n, "Cannot encode bounded native event"); return false;
  }
  n->ready = owned; n->wire = wire; n->kind = kind;
  return true;
}

static void static_event(native_backend *n, lie_agent_event_kind kind, const char *wire) {
  n->kind = kind; n->wire = wire;
}

static json_object *string_field(const char *key, const char *text) {
  json_object *o = json_object_new_object();
  if (o) json_object_object_add(o, key, json_object_new_string(text));
  return o;
}

static bool copy_call(native_backend *n, const lie_output_call *call) {
  if (!call || !call->id || !*call->id || !call->name || !*call->name || !call->arguments_json ||
      call->index != json_object_array_length(n->calls) || call->index >= 64 ||
      strlen(call->arguments_json) != call->arguments_bytes ||
      !output_budget(n, strlen(call->id) + strlen(call->name) + call->arguments_bytes)) {
    fail(n, "Invalid native tool call"); return false;
  }
  la_error e = {{0}};
  json_object *args = la_json(call->arguments_json, call->arguments_bytes, &e);
  bool valid = json_object_is_type(args, json_type_object);
  json_object_put(args);
  for (size_t i = 0; valid && i < json_object_array_length(n->calls); ++i) {
    json_object *previous = json_object_array_get_idx(n->calls, i);
    if (!strcmp(la_string(previous, "id"), call->id)) valid = false;
  }
  if (!valid) { fail(n, "Invalid or duplicate native tool call"); return false; }
  json_object *o = string_field("id", call->id), *fn = string_field("name", call->name);
  if (!o || !fn) { json_object_put(o); json_object_put(fn); fail(n, "Cannot allocate native tool call"); return false; }
  json_object_object_add(o, "type", json_object_new_string("function"));
  json_object_object_add(fn, "arguments", json_object_new_string_len(call->arguments_json, (int)call->arguments_bytes));
  json_object_object_add(o, "function", fn);
  if (json_object_array_add(n->calls, o)) { json_object_put(o); fail(n, "Cannot retain native tool call"); return false; }
  return true;
}

static void terminal(native_backend *n) {
  if (n->terminal_stage == 1) {
    n->terminal_stage = 2;
    if (n->final.prepared) {
      json_object *usage = json_object_new_object();
      if (usage) {
        json_object_object_add(usage, "prompt_tokens", json_object_new_int64(n->final.prompt_tokens));
        json_object_object_add(usage, "completion_tokens", json_object_new_int64(n->final.output_tokens));
        json_object_object_add(usage, "reasoning_tokens", json_object_new_int64(n->final.reasoning_tokens));
        json_object_object_add(usage, "cached_tokens", json_object_new_int64(n->final.cached_tokens));
        json_object_object_add(usage, "live_cached_tokens", json_object_new_int64(n->final.live_cached_tokens));
        json_object_object_add(usage, "ssd_cached_tokens", json_object_new_int64(n->final.ssd_cached_tokens));
        if (put_event(n, LIE_AGENT_EVENT_USAGE, usage)) return;
      } else fail(n, "Cannot allocate native usage event");
    }
  }
  if (n->terminal_stage == 2) {
    n->terminal_stage = 3;
    if (!n->failed && !n->cancelled) {
      json_object *turn = json_object_new_object(), *message = string_field("role", "assistant");
      if (turn && message) {
        json_object_object_add(message, "content", n->text.bytes ? json_object_new_string(n->text.text) : NULL);
        if (n->reasoning.bytes) json_object_object_add(message, "reasoning_content", json_object_new_string(n->reasoning.text));
        if (json_object_array_length(n->calls)) json_object_object_add(message, "tool_calls", json_object_get(n->calls));
        json_object_object_add(turn, "message", message);
        json_object_object_add(turn, "finish_reason", json_object_new_string(n->reason == LIE_TURN_TOOL_CALLS ? "tool_calls" : n->reason == LIE_TURN_LENGTH ? "length" : "stop"));
        if (put_event(n, LIE_AGENT_EVENT_TURN, turn)) return;
      } else {
        json_object_put(turn); json_object_put(message); fail(n, "Cannot allocate native turn event");
      }
    }
    json_object *error = string_field("message", n->failed ? n->error : "Native operation cancelled");
    if (!put_event(n, LIE_AGENT_EVENT_ERROR, error))
      static_event(n, LIE_AGENT_EVENT_ERROR, "{\"message\":\"Native backend event allocation failed\"}");
    return;
  }
  if (n->terminal_stage == 3) {
    n->terminal_stage = 4;
    static_event(n, LIE_AGENT_EVENT_RETIRED, n->submitted ?
      "{\"scope\":\"native_job\",\"job_retired\":true,\"model_retired\":false}" :
      "{\"scope\":\"native_admission\",\"job_submitted\":false,\"model_retired\":false}");
  }
}

static int capabilities(void *opaque, lie_agent_backend_capabilities *out) {
  (void)opaque;
  if (!out || out->abi_version != LIE_AGENT_BACKEND_ABI || out->struct_size < sizeof(*out)) return -1;
  out->flags = LIE_AGENT_CAP_TEXT | LIE_AGENT_CAP_REASONING | LIE_AGENT_CAP_TOOLS |
               LIE_AGENT_CAP_USAGE | LIE_AGENT_CAP_RETIREMENT;
  out->max_request_bytes = out->max_event_bytes = LA_MESSAGE_LIMIT;
  return 0;
}

static int admit(void *opaque, uint64_t operation, const char *wire, size_t bytes) {
  native_backend *n = opaque;
  if (n->active || n->loan || n->wire) return 1;
  if (!operation || operation <= n->operation || !wire || bytes > LA_MESSAGE_LIMIT) return -1;
  la_error e = {{0}};
  json_object *checked = la_json(wire, bytes, &e);
  if (!checked) return -1;
  json_object_put(checked);
  lie_chat_request *request = calloc(1, sizeof(*request));
  char error[256] = {0};
  if (!request) return -1;
  if (!lie_chat_parse(wire, bytes, n->model, request, error) || !request->stream || request->choices != 1 ||
      request->background || request->store || request->previous_response_id) {
    lie_chat_free(request); free(request); return -1;
  }
  reset(n);
  n->calls = json_object_new_array();
  if (!n->calls) { lie_chat_free(request); free(request); return -1; }
  n->request = request; n->operation = operation; n->sequence = 0; n->active = true;
  return 0;
}

static void wait_ready(native_backend *n, int timeout_ms) {
  struct pollfd p = {n->job && !n->events_unavailable ? lie_job_event_fd(n->job) : lie_core_fd(n->core), POLLIN, 0};
  if (p.fd < 0) { fail(n, "Native event descriptor unavailable"); return; }
  if (poll(&p, 1, timeout_ms) < 0 && errno != EINTR) fail(n, "Native event poll failed");
  if (n->job && !n->events_unavailable) {
    if (lie_job_event_drain(n->job) != LIE_FLOW_OK) fail(n, "Native event drain failed");
  } else lie_core_drain(n->core);
}

static int progress(void *opaque, int timeout_ms) {
  native_backend *n = opaque;
  if (timeout_ms < 0 || timeout_ms > 1000) return -1;
  if (n->loan || n->wire || !n->active) return 0;
  if (n->terminal_stage) { terminal(n); return 0; }
  if (n->request) {
    lie_core_info info; lie_core_snapshot(n->core, &info);
    if (n->cancelled || n->failed) { free_request(n); n->terminal_stage = 1; terminal(n); return 0; }
    if (info.state != LIE_READY) {
      if (info.state == LIE_LOADING) { wait_ready(n, timeout_ms); return 0; }
      fail(n, info.error[0] ? info.error : "Native owner is not ready");
      free_request(n); n->terminal_stage = 1; terminal(n); return 0;
    }
    lie_core_request input; lie_chat_core_request(n->request, &input);
    int rc = lie_core_submit(n->core, &input, &n->job);
    if (rc == 1 || rc == 2) { wait_ready(n, timeout_ms); return 0; }
    free_request(n);
    if (rc) { fail(n, "Native owner refused the request"); n->terminal_stage = 1; terminal(n); return 0; }
    n->submitted = true;
    if (lie_job_event_fd(n->job) < 0) {
      n->events_unavailable = true; fail(n, "Cannot initialize native semantic consumer");
    }
  }
  if (n->events_unavailable) {
    lie_job_snapshot(n->job, &n->final);
    if (!n->final.retired) { wait_ready(n, timeout_ms); return 0; }
    lie_job_release(n->job); n->job = NULL;
    n->terminal_stage = 1; terminal(n); return 0;
  }
  for (unsigned count = 0; count < 32; ++count) {
    lie_event event;
    lie_flow_status status = lie_job_event_next(n->job, &event);
    if (status == LIE_FLOW_WOULD_BLOCK) { wait_ready(n, timeout_ms); return 0; }
    if (status != LIE_FLOW_OK) { fail(n, "Invalid native semantic stream state"); return -1; }
    if (event.kind == LIE_EVENT_TURN_END) {
      if (!event.info.retired) { fail(n, "Native terminal event precedes retirement"); return -1; }
      n->final = event.info; n->reason = event.reason;
      if (event.reason == LIE_TURN_CANCELLED) n->cancelled = true;
      if (event.reason == LIE_TURN_ERROR || event.info.output_invalid)
        fail(n, event.info.error[0] ? event.info.error : "Native turn failed validation");
      lie_job_release(n->job); n->job = NULL;
      n->terminal_stage = 1; terminal(n); return 0;
    }
    bool expose = false;
    if (!n->failed && !n->cancelled) {
      if (event.kind == LIE_EVENT_TEXT || event.kind == LIE_EVENT_REASONING) {
        text_buffer *dest = event.kind == LIE_EVENT_TEXT ? &n->text : &n->reasoning;
        if (append(n, dest, event.text, event.bytes)) {
          json_object *o = json_object_new_object();
          if (o) json_object_object_add(o, "text", json_object_new_string_len(event.text, (int)event.bytes));
          expose = put_event(n, event.kind == LIE_EVENT_TEXT ? LIE_AGENT_EVENT_TEXT : LIE_AGENT_EVENT_REASONING, o);
        }
      } else if (event.kind == LIE_EVENT_TOOL_CALL) (void)copy_call(n, event.call);
      else if (event.kind == LIE_EVENT_TOOL_START || event.kind == LIE_EVENT_TOOL_ARGUMENT_DELTA) {
        json_object *a = json_object_new_array(), *o = json_object_new_object(), *fn = json_object_new_object();
        if (a && o && fn && event.call) {
          json_object_object_add(o, "index", json_object_new_int64((int64_t)event.call->index));
          if (event.kind == LIE_EVENT_TOOL_START) {
            json_object_object_add(o, "id", json_object_new_string(event.call->id));
            json_object_object_add(o, "type", json_object_new_string("function"));
            json_object_object_add(fn, "name", json_object_new_string(event.call->name));
          } else json_object_object_add(fn, "arguments", json_object_new_string_len(event.call->arguments_json, (int)event.call->arguments_bytes));
          json_object_object_add(o, "function", fn); json_object_array_add(a, o);
          expose = put_event(n, LIE_AGENT_EVENT_TOOL_DELTA, a);
        } else {
          json_object_put(a); json_object_put(o); json_object_put(fn); fail(n, "Cannot encode native tool delta");
        }
      }
    }
    if (expose) { n->core_event = event; n->core_loan = true; return 0; }
    if (lie_job_event_ack(n->job, &event, !n->failed && !n->cancelled) != LIE_FLOW_OK) {
      fail(n, "Cannot release native event"); return -1;
    }
  }
  return 0;
}

static int next(void *opaque, lie_agent_backend_event *out) {
  native_backend *n = opaque;
  if (!out || n->loan) return -1;
  if (!n->wire) return 0;
  n->held = (lie_agent_backend_event){n->operation, ++n->sequence, n->kind, n->wire, strlen(n->wire)};
  n->loan = true; *out = n->held; return 1;
}

static void release(void *opaque, lie_agent_backend_event *event) {
  native_backend *n = opaque;
  if (!event || !n->loan || event->operation != n->held.operation || event->sequence != n->held.sequence ||
      event->json != n->held.json) return;
  if (n->core_loan) {
    if (lie_job_event_ack(n->job, &n->core_event, !n->failed && !n->cancelled) != LIE_FLOW_OK)
      fail(n, "Cannot release borrowed native event");
    n->core_loan = false;
  }
  if (n->kind == LIE_AGENT_EVENT_RETIRED) n->active = false;
  json_object_put(n->ready); n->ready = NULL; n->wire = NULL; n->loan = false;
  *event = (lie_agent_backend_event){0};
}

static int cancel(void *opaque, uint64_t operation) {
  native_backend *n = opaque;
  if (!n->active || operation != n->operation) return -1;
  n->cancelled = true;
  if (n->job) lie_job_cancel(n->job);
  return 0;
}

static int close_backend(void *opaque) {
  native_backend *n = opaque;
  if (n->active || n->loan || n->wire || n->job) return 1;
  reset(n); free(n->model); free(n); return 0;
}

int la_native_backend(lie_agent_backend_ops *out, lie_core *core, const char *model, la_error *e) {
  if (!out || !core || !model || !*model || strlen(model) > 256) {
    la_fail(e, "Invalid native backend configuration"); return -1;
  }
  native_backend *n = calloc(1, sizeof(*n));
  if (!n) { la_fail(e, "Cannot allocate native backend"); return -1; }
  n->core = core; n->model = strdup(model);
  if (!n->model) { free(n); la_fail(e, "Cannot copy native model identity"); return -1; }
  *out = (lie_agent_backend_ops){LIE_AGENT_BACKEND_ABI, sizeof(*out), n,
    capabilities, admit, progress, next, release, cancel, close_backend};
  return 0;
}
