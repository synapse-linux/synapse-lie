/* SPDX-License-Identifier: MIT */
#include "server_internal.h"
#include "event_delivery.h"
#include "openai_single.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void lie_http_pump_single(connection *c) {
  if (c->closing || c->writing || !c->job)
    return;
  lie_job_info info;
  lie_job_snapshot(c->job, &info);
  if (!c->responded && info.retired &&
      (info.finish == LIE_FINISH_BACKEND ||
       info.finish == LIE_FINISH_INVALID)) {
    lie_http_job_error(c, &info);
    return;
  }
  if (c->streaming && !c->responded && info.prepared) {
    const char *header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; "
                         "charset=utf-8\r\nConnection: close\r\nCache-Control: "
                         "no-store\r\nX-Content-Type-Options: "
                         "nosniff\r\nX-Accel-Buffering: no\r\n\r\n";
    char *intro =
        c->responses
            ? lie_response_begin(c->request_id, c->owner->model_id, c->created,
                                 &c->response_sequence, false)
            : lie_wire_chunk(c->request_id, c->owner->model_id, c->created, "",
                             0, true);
    c->response_text_started = false;
    intro = lie_http_decorate_wire(c, intro, true);
    if (!intro) {
      lie_http_close_connection(c);
      return;
    }
    size_t n = strlen(header) + strlen(intro);
    char *body = malloc(n + 1);
    if (body)
      snprintf(body, n + 1, "%s%s", header, intro);
    free(intro);
    c->responded = true;
    lie_http_record_response(c, 200);
    lie_http_queue_write(c, body, n, WRITE_STREAM);
    return;
  }
  if (c->streaming && !c->responded)
    return;
  for (;;) {
    lie_flow_status status = lie_http_event_next(c, c->record != NULL);
    if (status == LIE_FLOW_WOULD_BLOCK || status == LIE_FLOW_CLOSED)
      return;
    if (status != LIE_FLOW_OK) {
      lie_http_close_connection(c);
      return;
    }
    bool terminal = c->delivery.event.kind == LIE_EVENT_TURN_END;
    if (c->delivery.event.kind == LIE_EVENT_PROGRESS) {
      lie_http_event_release(c);
      continue;
    }
    if (c->delivery.event.kind == LIE_EVENT_REASONING) {
      if (!lie_http_output_append(&c->reasoning, &c->reasoning_capacity,
                         &c->reasoning_bytes, c->delivery.event.text, c->delivery.event.bytes)) {
        lie_http_close_connection(c);
        lie_http_event_release(c);
        return;
      }
      if (c->streaming && c->delivery.event.bytes) {
        char *chunk =
            c->responses
                ? lie_response_reasoning_event(
                      c->request_id, c->delivery.event.text, c->delivery.event.bytes,
                      &c->response_sequence, &c->response_reasoning_started)
                : lie_wire_reasoning_chunk(c->request_id, c->owner->model_id,
                                           c->created, c->delivery.event.text,
                                           c->delivery.event.bytes);
        lie_http_queue_write(c, chunk, chunk ? strlen(chunk) : 0, WRITE_STREAM);
        return;
      }
      lie_http_event_release(c);
      continue;
    }
    if(c->delivery.event.kind==LIE_EVENT_TOOL_START || c->delivery.event.kind==LIE_EVENT_TOOL_ARGUMENT_DELTA) {
      if(c->streaming) {
        bool start=c->delivery.event.kind==LIE_EVENT_TOOL_START;
        char *chunk =
            c->responses
                ? lie_response_tool_event(
                      c->request_id, c->delivery.event.call, start,
                      c->delivery.event.call->index +
                          (c->response_text_started ? 1 : 0) +
                          (c->response_reasoning_started ? 1 : 0),
                      &c->response_sequence)
                : lie_wire_tool_event(c->request_id, c->owner->model_id,
                                      c->created, c->delivery.event.call, start);
        c->semantic_streamed=true;
        if(start) c->tool_start_count=c->delivery.event.call->index+1;
        lie_http_queue_write(c,chunk,chunk?strlen(chunk):0,WRITE_STREAM);return;
      }
      lie_http_event_release(c);continue;
    }
    if (c->delivery.event.kind == LIE_EVENT_TOOL_CALL) {
      json_object *call = lie_output_call_json(c->delivery.event.call);
      if (!c->calls)
        c->calls = json_object_new_array();
      if (!call || !c->calls) {
        json_object_put(call);
        lie_http_close_connection(c);
        lie_http_event_release(c);
        return;
      }
      json_object_array_add(c->calls, call);
      lie_http_event_release(c);
      continue;
    }
    const char *text = c->delivery.event.text;
    size_t bytes = c->delivery.event.bytes;
    if (terminal)
      info = c->delivery.event.info;
    if (!c->streaming || c->buffer_tool_turn || c->responses) {
      if (!lie_http_output_append(&c->text, &c->text_capacity, &c->text_bytes, text,
                         bytes)) {
        lie_http_close_connection(c);
        lie_http_event_release(c);
        return;
      }
      if (!terminal) {
        if (c->streaming && bytes) {
          char *chunk =
              c->responses
                  ? lie_response_text_event_at(
                        c->request_id, text, bytes, &c->response_sequence,
                        &c->response_text_started,
                        c->response_reasoning_started ? 1 : 0)
                  : lie_wire_chunk(c->request_id, c->owner->model_id,
                                   c->created, text, bytes, false);
          c->semantic_streamed=true;
          lie_http_queue_write(c, chunk, chunk ? strlen(chunk) : 0, WRITE_STREAM);
          return;
        }
        lie_http_event_release(c);
        continue;
      }
      bool finished =
          info.finish == LIE_FINISH_STOP || info.finish == LIE_FINISH_LENGTH;
      if (!finished) {
        if (info.output_invalid)
          lie_http_telemetry_tool_error(c->owner);
        if (!c->streaming) {
          if (info.output_invalid)
            lie_http_error_detail(c, 502, "invalid_tool_output", info.error);
          else
            lie_http_job_error(c, &info);
        } else {
          char *end = c->responses
                          ? lie_response_end(c->request_id, c->owner->model_id,
                                             c->created, "", 0, NULL, &info,
                                             &c->response_sequence, false)
                          : lie_wire_end(c->request_id, c->owner->model_id,
                                         c->created, &info, false);
          lie_http_queue_write(c, end, end ? strlen(end) : 0, WRITE_STREAM_END);
        }
        return;
      }
      if (c->buffer_tool_turn) {
        json_object *message = json_object_new_object();
        if (!message) {
          lie_http_close_connection(c);
          return;
        }
        json_object_object_add(message, "role",
                               json_object_new_string("assistant"));
        json_object_object_add(
            message, "content",
            c->text_bytes || !c->calls
                ? json_object_new_string_len(c->text, (int)c->text_bytes)
                : NULL);
        if (c->reasoning_bytes)
          json_object_object_add(message, "reasoning_content",
                                 json_object_new_string_len(
                                     c->reasoning, (int)c->reasoning_bytes));
        if (c->calls)
          json_object_object_add(message, "tool_calls",
                                 json_object_get(c->calls));
        char *response =
            c->responses
                ? (c->streaming
                       ? lie_response_end_reasoning(
                             c->request_id, c->owner->model_id, c->created,
                             c->text, c->text_bytes, c->calls, &info,
                             &c->response_sequence, c->response_text_started,
                             c->tool_start_count,
                             c->reasoning ? c->reasoning : "",
                             c->reasoning_bytes, c->response_reasoning_started)
                       : lie_http_json_text(lie_response_object(
                             c->request_id, c->owner->model_id, c->created,
                             c->text, c->text_bytes, c->calls, &info)))
            : c->streaming && c->semantic_streamed
                ? lie_wire_end(c->request_id, c->owner->model_id, c->created,
                               &info, c->include_usage)
                : lie_wire_message(c->request_id, c->owner->model_id,
                                   c->created, message, &info, c->streaming,
                                   c->include_usage);
        json_object_put(message);
        if (c->streaming)
          lie_http_queue_write(c, response, response ? strlen(response) : 0,
                      WRITE_STREAM_END);
        else {
          lie_http_respond(c, 200, "application/json", response);
          free(response);
        }
        return;
      }
      if (c->responses && c->streaming) {
        char *end = lie_response_end_reasoning(
            c->request_id, c->owner->model_id, c->created, c->text,
            c->text_bytes, NULL, &info, &c->response_sequence,
            c->response_text_started, 0, c->reasoning ? c->reasoning : "",
            c->reasoning_bytes, c->response_reasoning_started);
        lie_http_queue_write(c, end, end ? strlen(end) : 0, WRITE_STREAM_END);
        return;
      }
      char *response =
          c->responses
              ? lie_http_json_text(lie_response_object(c->request_id, c->owner->model_id,
                                              c->created, c->text,
                                              c->text_bytes, NULL, &info))
              : lie_wire_completion(c->request_id, c->owner->model_id,
                                    c->created, c->text, c->text_bytes, &info);
      lie_http_respond(c, 200, "application/json", response);
      free(response);
      return;
    }
    if (!terminal) {
      if (!bytes) {
        lie_http_event_release(c);
        continue;
      }
      char *chunk = lie_wire_chunk(c->request_id, c->owner->model_id,
                                   c->created, text, bytes, false);
      lie_http_queue_write(c, chunk, chunk ? strlen(chunk) : 0, WRITE_STREAM);
      return;
    }
    char *end = lie_wire_end(c->request_id, c->owner->model_id, c->created,
                             &info, c->include_usage);
    lie_http_queue_write(c, end, end ? strlen(end) : 0, WRITE_STREAM_END);
    return;
  }
}
