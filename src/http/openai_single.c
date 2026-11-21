/* SPDX-License-Identifier: MIT */
#include "openai_pump.h"
#include "request_transport.h"
#include "openai_wire.h"
#include "json_text.h"
#include "lie/responses.h"
#include "lie/wire.h"
#include "event_delivery.h"
#include "openai_single.h"
#include <stdlib.h>
#include <string.h>

/* Terminal projection runs once per choice. Keep it outside the event loop so
 * event acquisition and credit release remain visible in the pump. */
static void publish_terminal(connection *c, bool streaming, char *owned) {
  if (streaming) {
    lie_http_queue_write(c, owned, owned ? strlen(owned) : 0,
                         WRITE_STREAM_END);
  } else {
    lie_http_respond(c, 200, "application/json", owned);
    free(owned);
  }
}

static void finish_single(connection *c, lie_http_pump_view view,
                          const lie_job_info *info) {
  lie_http_request_state *r = view.request;
  if (lie_http_terminal_failure(c, info)) {
    if (r->streaming && *view.responded) {
      char *end = r->responses
                      ? lie_response_end(r->request_id, view.model_id,
                                         r->created, "", 0, NULL, info,
                                         &r->response_sequence, false)
                      : lie_wire_end(r->request_id, view.model_id,
                                     r->created, info, false);
      publish_terminal(c, true, end);
    }
    return;
  }
  if (r->buffer_tool_turn) {
    /* Every reasoning delta has already been sent on a streaming turn.
     * The fallback message can still carry buffered answer text or calls. */
    json_object *message = lie_http_assistant_message(
        r->output.text, r->output.text_bytes, r->output.reasoning,
        r->streaming ? 0 : r->output.reasoning_bytes, r->output.calls);
    if (!message) {
      lie_http_close_connection(c);
      return;
    }
    char *response =
        r->responses
            ? (r->streaming
                   ? lie_response_end_reasoning(
                         r->request_id, view.model_id, r->created,
                         r->output.text, r->output.text_bytes,
                         r->output.calls, info,
                         &r->response_sequence, r->response_text_started,
                         r->tool_start_count,
                         r->output.reasoning ? r->output.reasoning : "",
                         r->output.reasoning_bytes,
                         r->response_reasoning_started)
                   : lie_http_json_text(lie_response_object(
                         r->request_id, view.model_id, r->created,
                         r->output.text, r->output.text_bytes,
                         r->output.calls, info)))
            : r->streaming && r->output.semantic_streamed
                ? lie_wire_end(r->request_id, view.model_id, r->created,
                               info, r->include_usage)
                : lie_wire_message(r->request_id, view.model_id,
                                   r->created, message, info, r->streaming,
                                   r->include_usage);
    json_object_put(message);
    publish_terminal(c, r->streaming, response);
    return;
  }
  if (r->responses && r->streaming) {
    char *end = lie_response_end_reasoning(
        r->request_id, view.model_id, r->created, r->output.text,
        r->output.text_bytes, NULL, info, &r->response_sequence,
        r->response_text_started, 0,
        r->output.reasoning ? r->output.reasoning : "",
        r->output.reasoning_bytes, r->response_reasoning_started);
    publish_terminal(c, true, end);
    return;
  }
  char *response =
      r->responses
          ? lie_http_json_text(lie_response_object(r->request_id,
                                                  view.model_id, r->created,
                                                  r->output.text,
                                                  r->output.text_bytes, NULL,
                                                  info))
          : lie_wire_completion(r->request_id, view.model_id, r->created,
                                r->output.text, r->output.text_bytes, info);
  publish_terminal(c, false, response);
}

void lie_http_pump_single(connection *c, lie_http_pump_view view) {
  lie_http_request_state *r = view.request;
  if (*view.closing || *view.writing || !r->job)
    return;
  lie_job_info info;
  lie_job_snapshot(r->job, &info);
  if (!*view.responded && info.retired &&
      (info.finish == LIE_FINISH_BACKEND ||
       info.finish == LIE_FINISH_INVALID)) {
    (void)lie_http_terminal_failure(c, &info);
    return;
  }
  if (r->streaming && !*view.responded && info.prepared) {
    char *intro =
        r->responses
            ? lie_response_begin(r->request_id, view.model_id, r->created,
                                 &r->response_sequence, false)
            : lie_wire_chunk(r->request_id, view.model_id, r->created, "",
                             0, true);
    r->response_text_started = false;
    intro = lie_http_decorate_wire(c, intro, true);
    lie_http_begin_stream(c, intro, WRITE_STREAM, true);
    return;
  }
  if (r->streaming && !*view.responded)
    return;
  for (;;) {
    bool retain_text = !r->streaming || r->buffer_tool_turn || r->responses;
    lie_http_output_next_status status = lie_http_request_next_output(
        r, &r->output, r->record != NULL, retain_text, *view.closing);
    if (status == LIE_HTTP_OUTPUT_WAIT)
      return;
    if (status == LIE_HTTP_OUTPUT_FLOW_ERROR) {
      lie_http_close_connection(c);
      return;
    }
    if (status == LIE_HTTP_OUTPUT_COPY_ERROR) {
      lie_http_close_connection(c);
      lie_http_request_event_release(r, *view.closing);
      return;
    }
    bool terminal = r->delivery.event.kind == LIE_EVENT_TURN_END;
    if (r->delivery.event.kind == LIE_EVENT_REASONING) {
      if (r->streaming && r->delivery.event.bytes) {
        char *chunk =
            r->responses
                ? lie_response_reasoning_event(
                      r->request_id, r->delivery.event.text, r->delivery.event.bytes,
                      &r->response_sequence, &r->response_reasoning_started)
                : lie_wire_reasoning_chunk(r->request_id, view.model_id,
                                           r->created, r->delivery.event.text,
                                           r->delivery.event.bytes);
        lie_http_queue_write(c, chunk, chunk ? strlen(chunk) : 0, WRITE_STREAM);
        return;
      }
      lie_http_request_event_release(r, *view.closing);
      continue;
    }
    if(r->delivery.event.kind==LIE_EVENT_TOOL_START || r->delivery.event.kind==LIE_EVENT_TOOL_ARGUMENT_DELTA) {
      if(r->streaming) {
        bool start=r->delivery.event.kind==LIE_EVENT_TOOL_START;
        char *chunk =
            r->responses
                ? lie_response_tool_event(
                      r->request_id, r->delivery.event.call, start,
                      r->delivery.event.call->index +
                          (r->response_text_started ? 1 : 0) +
                          (r->response_reasoning_started ? 1 : 0),
                      &r->response_sequence)
                : lie_wire_tool_event(r->request_id, view.model_id,
                                      r->created, r->delivery.event.call, start);
        r->output.semantic_streamed = true;
        if(start) r->tool_start_count=r->delivery.event.call->index+1;
        lie_http_queue_write(c,chunk,chunk?strlen(chunk):0,WRITE_STREAM);return;
      }
      lie_http_request_event_release(r, *view.closing);continue;
    }
    if (r->delivery.event.kind == LIE_EVENT_TOOL_CALL) {
      lie_http_request_event_release(r, *view.closing);
      continue;
    }
    const char *text = r->delivery.event.text;
    size_t bytes = r->delivery.event.bytes;
    if (terminal)
      info = r->delivery.event.info;
    if (retain_text) {
      if (!terminal) {
        if (r->streaming && bytes) {
          char *chunk =
              r->responses
                  ? lie_response_text_event_at(
                        r->request_id, text, bytes, &r->response_sequence,
                        &r->response_text_started,
                        r->response_reasoning_started ? 1 : 0)
                  : lie_wire_chunk(r->request_id, view.model_id,
                                   r->created, text, bytes, false);
          r->output.semantic_streamed = true;
          lie_http_queue_write(c, chunk, chunk ? strlen(chunk) : 0, WRITE_STREAM);
          return;
        }
        lie_http_request_event_release(r, *view.closing);
        continue;
      }
      finish_single(c, view, &info);
      return;
    }
    if (!terminal) {
      if (!bytes) {
        lie_http_request_event_release(r, *view.closing);
        continue;
      }
      char *chunk = lie_wire_chunk(r->request_id, view.model_id,
                                   r->created, text, bytes, false);
      lie_http_queue_write(c, chunk, chunk ? strlen(chunk) : 0, WRITE_STREAM);
      return;
    }
    char *end = lie_wire_end(r->request_id, view.model_id, r->created,
                             &info, r->include_usage);
    lie_http_queue_write(c, end, end ? strlen(end) : 0, WRITE_STREAM_END);
    return;
  }
}
