/* SPDX-License-Identifier: MIT */
#include "server_internal.h"
#include "event_delivery.h"
#include "openai_choices.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void lie_http_choice_event(uv_poll_t *poll, int status, int events) {
  choice_output *row = poll->data;
  if (status < 0 || !(events & UV_READABLE)) {
    lie_http_close_connection(row->parent);
    return;
  }
  connection *c = row->parent;
  unsigned index = (unsigned)(row - c->choice);
  lie_job_event_drain(lie_choices_job(c->choices, index));
  lie_http_pump_choices(c);
}
static json_object *choices_completion(connection *c) {
  json_object *out = NULL, *choices = json_object_new_array();
  uint64_t tokens = 0, reasoning_tokens = 0;
  unsigned prompt = 0;
  for (unsigned i = 0; i < c->choice_count; ++i) {
    json_object *child = c->choice[i].completion, *list = NULL;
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
    tokens += c->choice[i].info.output_tokens;
    reasoning_tokens += c->choice[i].info.reasoning_tokens;
    prompt = c->choice[i].info.prompt_tokens;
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
  if (c->closing || c->writing)
    return;
  if (c->streaming && !c->responded) {
    bool prepared = false;
    for (unsigned i = 0; i < c->choice_count; ++i) {
      lie_job_info info;
      lie_job_snapshot(lie_choices_job(c->choices, i), &info);
      if (info.retired && (info.finish == LIE_FINISH_INVALID ||
                           info.finish == LIE_FINISH_BACKEND)) {
        lie_http_job_error(c, &info);
        return;
      }
      prepared |= info.prepared;
    }
    if (!prepared)
      return;
    char *intro = strdup("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; "
                         "charset=utf-8\r\nConnection: close\r\nCache-Control: "
                         "no-store\r\nX-Accel-Buffering: no\r\n\r\n");
    for (unsigned i = 0; i < c->choice_count && intro; ++i)
      intro = lie_http_wire_join(
          intro,
          lie_wire_reindex(lie_wire_chunk(c->request_id, c->owner->model_id,
                                          c->created, "", 0, true),
                           i, false));
    c->responded = true;
    lie_http_record_response(c, 200);
    lie_http_queue_write(c, intro, intro ? strlen(intro) : 0, WRITE_STREAM);
    return;
  }
  for (unsigned scan = 0; scan < c->choice_count; ++scan) {
    unsigned i = (c->choice_cursor + scan) % c->choice_count;
    choice_output *row = &c->choice[i];
    if (row->done)
      continue;
    c->job = lie_choices_job(c->choices, i);
    for (;;) {
      lie_flow_status rc = lie_http_event_next(c, c->record && i == 0);
      if (rc == LIE_FLOW_WOULD_BLOCK || rc == LIE_FLOW_CLOSED)
        break;
      if (rc != LIE_FLOW_OK) {
        lie_http_close_connection(c);
        return;
      }
      bool terminal = c->delivery.event.kind == LIE_EVENT_TURN_END;
      if (c->delivery.event.kind == LIE_EVENT_PROGRESS) {
        lie_http_event_release(c);
        continue;
      }
      if(c->delivery.event.kind==LIE_EVENT_TOOL_START || c->delivery.event.kind==LIE_EVENT_TOOL_ARGUMENT_DELTA) {
        if(c->streaming) {
          char *chunk=lie_wire_reindex(lie_wire_tool_event(c->request_id,c->owner->model_id,
              c->created,c->delivery.event.call,c->delivery.event.kind==LIE_EVENT_TOOL_START),i,false);
          row->semantic_streamed=true;c->choice_cursor=(i+1)%c->choice_count;
          lie_http_queue_write(c,chunk,chunk?strlen(chunk):0,WRITE_STREAM);return;
        }
        lie_http_event_release(c);continue;
      }
      if (c->delivery.event.kind == LIE_EVENT_TOOL_CALL) {
        if (!row->calls)
          row->calls = json_object_new_array();
        json_object *call = lie_output_call_json(c->delivery.event.call);
        if (!call || !row->calls) {
          json_object_put(call);
          lie_http_close_connection(c);
          lie_http_event_release(c);
          return;
        }
        json_object_array_add(row->calls, call);
        lie_http_event_release(c);
        continue;
      }
      if (c->delivery.event.kind == LIE_EVENT_REASONING) {
        if (!lie_http_output_append(&row->reasoning, &row->reasoning_capacity,
                           &row->reasoning_bytes, c->delivery.event.text,
                           c->delivery.event.bytes)) {
          lie_http_close_connection(c);
          lie_http_event_release(c);
          return;
        }
        if (c->streaming && c->delivery.event.bytes) {
          char *chunk =
              lie_wire_reindex(lie_wire_reasoning_chunk(
                                   c->request_id, c->owner->model_id,
                                   c->created, c->delivery.event.text, c->delivery.event.bytes),
                               i, false);
          row->semantic_streamed = true;
          c->choice_cursor = (i + 1) % c->choice_count;
          lie_http_queue_write(c, chunk, chunk ? strlen(chunk) : 0, WRITE_STREAM);
          return;
        }
        lie_http_event_release(c);
        continue;
      }
      if (!lie_http_output_append(&row->text, &row->capacity, &row->bytes, c->delivery.event.text,
                         c->delivery.event.bytes)) {
        lie_http_close_connection(c);
        lie_http_event_release(c);
        return;
      }
      if (!terminal) {
        if (c->streaming && c->delivery.event.bytes) {
          row->semantic_streamed=true;
          c->choice_cursor = (i + 1) % c->choice_count;
          c->logprob_cursor = row->logprob_cursor;
          char *chunk = lie_wire_reindex(
              lie_wire_chunk(c->request_id, c->owner->model_id, c->created,
                             c->delivery.event.text, c->delivery.event.bytes, false),
              i, false);
          lie_http_queue_write(c, chunk, chunk ? strlen(chunk) : 0, WRITE_STREAM);
          row->logprob_cursor = c->logprob_cursor;
          return;
        }
        lie_http_event_release(c);
        continue;
      }
      row->info = c->delivery.event.info;
      row->done = true;
      ++c->choice_done;
      if (row->info.finish != LIE_FINISH_STOP &&
          row->info.finish != LIE_FINISH_LENGTH) {
        lie_choices_cancel(c->choices);
        if (!c->streaming)
          lie_http_job_error(c, &row->info);
        else {
          char *end = lie_wire_end(c->request_id, c->owner->model_id,
                                   c->created, &row->info, false);
          lie_http_queue_write(c, end, end ? strlen(end) : 0, WRITE_STREAM_END);
        }
        return;
      }
      json_object *message = json_object_new_object();
      json_object_object_add(message, "role",
                             json_object_new_string("assistant"));
      json_object_object_add(
          message, "content",
          row->bytes || !row->calls
              ? json_object_new_string_len(row->text, (int)row->bytes)
              : NULL);
      if (row->reasoning_bytes)
        json_object_object_add(message, "reasoning_content",
                               json_object_new_string_len(
                                   row->reasoning, (int)row->reasoning_bytes));
      if (row->calls)
        json_object_object_add(message, "tool_calls",
                               json_object_get(row->calls));
      char *plain = lie_wire_reindex(
          lie_wire_message(c->request_id, c->owner->model_id, c->created,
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
      bool last = c->choice_done == c->choice_count;
      char *chunk = NULL;
      if (c->streaming) {
        c->logprob_cursor = 0;
        chunk =
            c->buffer_tool_turn && !row->semantic_streamed
                ? lie_wire_message(c->request_id, c->owner->model_id,
                                   c->created, message, &row->info, true, false)
                : lie_wire_end(c->request_id, c->owner->model_id, c->created,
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
        if (c->stored) {
          size_t charge = strlen(json_object_to_json_string_ext(
                              complete, JSON_C_TO_STRING_PLAIN)) *
                              8 +
                          8192;
          if (!lie_record_charge(c->stored->record, charge)) {
            lie_record_view v;
            lie_record_snapshot(c->stored->record, &v);
            lie_records_delete(c->owner->records, v.id);
            json_object_put(complete);
            free(chunk);
            if (c->streaming) {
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
          c->stored->completion = json_object_get(complete);
        }
        if (!c->streaming) {
          c->logprobs = false;
          char *body = lie_http_json_text(complete);
          lie_http_respond(c, 200, "application/json", body);
          free(body);
          return;
        }
        if (c->include_usage) {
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
      if (c->streaming) {
        c->choice_cursor = (i + 1) % c->choice_count;
        lie_http_queue_write(c, chunk, chunk ? strlen(chunk) : 0, WRITE_STREAM);
        return;
      }
      break;
    }
  }
}
