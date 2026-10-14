/* SPDX-License-Identifier: MIT */
#include "server_internal.h"
#include "event_delivery.h"
#include "openai_choices.h"
#include "stored_lifecycle.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void lie_http_choice_event(uv_poll_t *poll, int status, int events) {
  choice_poll *row = poll->data;
  if (status < 0 || !(events & UV_READABLE)) {
    lie_http_close_connection(row->parent);
    return;
  }
  connection *c = row->parent;
  unsigned index = (unsigned)(row - c->choice_poll);
  lie_job_event_drain(lie_choices_job(c->request.choices, index));
  lie_http_pump_choices(c);
}
static json_object *choices_completion(connection *c) {
  lie_http_request_state *r = &c->request;
  json_object *out = NULL, *choices = json_object_new_array();
  uint64_t tokens = 0, reasoning_tokens = 0;
  unsigned prompt = 0;
  for (unsigned i = 0; i < r->choice_count; ++i) {
    json_object *child = r->choice[i].completion, *list = NULL;
    if (!child || !json_object_object_get_ex(child, "choices", &list)) {
      json_object_put(choices);
      json_object_put(out);
      return NULL;
    }
    if (!out && json_object_deep_copy(child, &out, NULL)) {
      json_object_put(choices);
      return NULL;
    }
    json_object_array_add(choices,
                          json_object_get(json_object_array_get_idx(list, 0)));
    tokens += r->choice[i].info.output_tokens;
    reasoning_tokens += r->choice[i].info.reasoning_tokens;
    prompt = r->choice[i].info.prompt_tokens;
  }
  json_object_object_add(out, "choices", choices);
  json_object *usage = json_object_new_object();
  json_object_object_add(usage, "prompt_tokens", json_object_new_int64(prompt));
  json_object_object_add(usage, "completion_tokens",
                         json_object_new_uint64(tokens));
  json_object_object_add(usage, "total_tokens",
                         json_object_new_uint64(prompt + tokens));
  json_object *details = json_object_new_object();
  json_object_object_add(details, "reasoning_tokens",
                         json_object_new_uint64(reasoning_tokens));
  json_object_object_add(usage, "completion_tokens_details", details);
  json_object_object_add(out, "usage", usage);
  json_object_object_del(out, "lie_timings");
  return out;
}
void lie_http_pump_choices(connection *c) {
  lie_http_request_state *r = &c->request;
  if (c->closing || c->writing)
    return;
  if (r->streaming && !c->responded) {
    bool prepared = false;
    for (unsigned i = 0; i < r->choice_count; ++i) {
      lie_job_info info;
      lie_job_snapshot(lie_choices_job(r->choices, i), &info);
      if (info.retired && (info.finish == LIE_FINISH_INVALID ||
                           info.finish == LIE_FINISH_BACKEND)) {
        (void)lie_http_terminal_failure(c, &info);
        return;
      }
      prepared |= info.prepared;
    }
    if (!prepared)
      return;
    char *intro = strdup("");
    for (unsigned i = 0; i < r->choice_count && intro; ++i)
      intro = lie_http_wire_join(
          intro,
          lie_wire_reindex(lie_wire_chunk(r->request_id, c->owner->model_id,
                                          r->created, "", 0, true),
                           i, false));
    lie_http_begin_stream(c, intro, WRITE_STREAM, false);
    return;
  }
  for (unsigned scan = 0; scan < r->choice_count; ++scan) {
    unsigned i = (r->choice_cursor + scan) % r->choice_count;
    lie_http_choice_state *row = &r->choice[i];
    if (row->done)
      continue;
    r->job = lie_choices_job(r->choices, i);
    for (;;) {
      lie_flow_status rc = lie_http_event_next(c, r->record && i == 0);
      if (rc == LIE_FLOW_WOULD_BLOCK || rc == LIE_FLOW_CLOSED)
        break;
      if (rc != LIE_FLOW_OK) {
        lie_http_close_connection(c);
        return;
      }
      bool terminal = r->delivery.event.kind == LIE_EVENT_TURN_END;
      if (r->delivery.event.kind == LIE_EVENT_PROGRESS) {
        lie_http_event_release(c);
        continue;
      }
      if (!lie_http_output_apply(&row->output, &r->delivery.event, true)) {
        lie_http_close_connection(c);
        lie_http_event_release(c);
        return;
      }
      if(r->delivery.event.kind==LIE_EVENT_TOOL_START || r->delivery.event.kind==LIE_EVENT_TOOL_ARGUMENT_DELTA) {
        if(r->streaming) {
          char *chunk=lie_wire_reindex(lie_wire_tool_event(r->request_id,c->owner->model_id,
              r->created,r->delivery.event.call,r->delivery.event.kind==LIE_EVENT_TOOL_START),i,false);
          row->output.semantic_streamed = true;
          r->choice_cursor = (i + 1) % r->choice_count;
          lie_http_queue_write(c,chunk,chunk?strlen(chunk):0,WRITE_STREAM);return;
        }
        lie_http_event_release(c);continue;
      }
      if (r->delivery.event.kind == LIE_EVENT_TOOL_CALL) {
        lie_http_event_release(c);
        continue;
      }
      if (r->delivery.event.kind == LIE_EVENT_REASONING) {
        if (r->streaming && r->delivery.event.bytes) {
          char *chunk =
              lie_wire_reindex(lie_wire_reasoning_chunk(
                                   r->request_id, c->owner->model_id,
                                   r->created, r->delivery.event.text, r->delivery.event.bytes),
                               i, false);
          row->output.semantic_streamed = true;
          r->choice_cursor = (i + 1) % r->choice_count;
          lie_http_queue_write(c, chunk, chunk ? strlen(chunk) : 0, WRITE_STREAM);
          return;
        }
        lie_http_event_release(c);
        continue;
      }
      if (!terminal) {
        if (r->streaming && r->delivery.event.bytes) {
          row->output.semantic_streamed = true;
          r->choice_cursor = (i + 1) % r->choice_count;
          r->logprob_cursor = row->logprob_cursor;
          char *chunk = lie_wire_reindex(
              lie_wire_chunk(r->request_id, c->owner->model_id, r->created,
                             r->delivery.event.text, r->delivery.event.bytes, false),
              i, false);
          lie_http_queue_write(c, chunk, chunk ? strlen(chunk) : 0, WRITE_STREAM);
          row->logprob_cursor = r->logprob_cursor;
          return;
        }
        lie_http_event_release(c);
        continue;
      }
      row->info = r->delivery.event.info;
      row->done = true;
      ++r->choice_done;
      if (lie_http_terminal_failure(c, &row->info)) {
        if (r->streaming && c->responded) {
          char *end = lie_wire_end(r->request_id, c->owner->model_id,
                                   r->created, &row->info, false);
          lie_http_queue_write(c, end, end ? strlen(end) : 0, WRITE_STREAM_END);
        }
        return;
      }
      json_object *message = lie_http_assistant_message(
          row->output.text, row->output.text_bytes, row->output.reasoning,
          row->output.reasoning_bytes, row->output.calls);
      if (!message) {
        lie_http_close_connection(c);
        return;
      }
      char *plain = lie_wire_reindex(
          lie_wire_message(r->request_id, c->owner->model_id, r->created,
                           message, &row->info, false, false),
          i, false);
      plain = lie_http_decorate_wire(c, plain, false);
      row->completion = plain ? json_tokener_parse(plain) : NULL;
      free(plain);
      if (!row->completion) {
        json_object_put(message);
        lie_http_close_connection(c);
        return;
      }
      bool last = r->choice_done == r->choice_count;
      char *chunk = NULL;
      if (r->streaming) {
        r->logprob_cursor = 0;
        chunk =
            r->buffer_tool_turn && !row->output.semantic_streamed
                ? lie_wire_message(r->request_id, c->owner->model_id,
                                   r->created, message, &row->info, true, false)
                : lie_wire_end(r->request_id, c->owner->model_id, r->created,
                               &row->info, false);
        chunk = lie_wire_reindex(chunk, i, false);
      }
      json_object_put(message);
      if (last) {
        json_object *complete = choices_completion(c);
        if (!complete) {
          free(chunk);
          lie_http_close_connection(c);
          return;
        }
        if (r->stored) {
          if (!lie_http_stored_complete_choices(r->stored, complete)) {
            json_object_put(complete);
            free(chunk);
            if (r->streaming) {
              char *failure =
                  strdup("data: "
                         "{\"error\":{\"message\":\"response_store_full\","
                         "\"type\":\"server_error\",\"code\":\"response_store_"
                         "full\"}}\n\ndata: [DONE]\n\n");
              lie_http_queue_write(c, failure, failure ? strlen(failure) : 0,
                          WRITE_STREAM_END);
            } else
              lie_http_error_response(c, 429, "response_store_full");
            return;
          }
        }
        if (!r->streaming) {
          r->logprobs = false;
          char *body = lie_http_json_text(complete);
          lie_http_respond(c, 200, "application/json", body);
          free(body);
          return;
        }
        if (r->include_usage) {
          json_object *usage = NULL;
          json_object_object_get_ex(complete, "usage", &usage);
          json_object_object_add(complete, "choices", json_object_new_array());
          json_object_object_add(complete, "usage", json_object_get(usage));
          const char *json =
              json_object_to_json_string_ext(complete, JSON_C_TO_STRING_PLAIN);
          size_t n = strlen(json) + 9;
          char *u = malloc(n);
          if (u)
            snprintf(u, n, "data: %s\n\n", json);
          chunk = lie_http_wire_join(chunk, u);
        }
        json_object_put(complete);
        chunk = lie_http_wire_join(chunk, strdup("data: [DONE]\n\n"));
        lie_http_queue_write(c, chunk, chunk ? strlen(chunk) : 0, WRITE_STREAM_END);
        return;
      }
      if (r->streaming) {
        r->choice_cursor = (i + 1) % r->choice_count;
        lie_http_queue_write(c, chunk, chunk ? strlen(chunk) : 0, WRITE_STREAM);
        return;
      }
      break;
    }
  }
}
