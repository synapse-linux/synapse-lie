/* SPDX-License-Identifier: MIT */
#include "openai_replay.h"
#include "openai_wire.h"
#include "lie/responses.h"

/* Replay reads the retained journal. Only the original job consumer owns
 * output credit and drains the job fd. */
lie_http_replay_result lie_http_replay_next(lie_http_replay_state *state,
                                             lie_record *record,
                                             const char *model_id) {
  if (!state || !record || !state->event || !model_id)
    return (lie_http_replay_result){.status = LIE_HTTP_REPLAY_ERROR};
  for (;;) {
    lie_record_view view;
    lie_record_snapshot(record, &view);
    char *part = NULL;
    if (!state->started) {
      state->started = true;
      state->text_started = false;
      part = lie_response_begin(view.id, model_id, view.created,
                                &state->sequence, false);
    } else if (state->index < lie_record_event_count(record)) {
      if (!lie_record_replay(record, state->index++, state->event))
        return (lie_http_replay_result){.status = LIE_HTTP_REPLAY_ERROR};
      if (state->event->kind == LIE_EVENT_REASONING && state->event->bytes) {
        part = lie_response_reasoning_event(
            view.id, state->event->text, state->event->bytes, &state->sequence,
            &state->reasoning_started);
      } else if (state->event->kind == LIE_EVENT_TOOL_START ||
                 state->event->kind == LIE_EVENT_TOOL_ARGUMENT_DELTA) {
        bool start = state->event->kind == LIE_EVENT_TOOL_START;
        part = lie_response_tool_event(
            view.id, state->event->call, start,
            state->event->call->index + (state->text_started ? 1 : 0) +
                (state->reasoning_started ? 1 : 0),
            &state->sequence);
        if (start)
          state->tool_start_count = state->event->call->index + 1;
      } else if (state->event->kind == LIE_EVENT_TEXT && state->event->bytes) {
        part = lie_response_text_event_at(
            view.id, state->event->text, state->event->bytes, &state->sequence,
            &state->text_started, state->reasoning_started ? 1 : 0);
      } else {
        continue;
      }
    } else if (view.done) {
      json_object *calls = lie_http_record_calls(&view);
      bool valid = view.info.finish == LIE_FINISH_STOP ||
                   view.info.finish == LIE_FINISH_LENGTH;
      part = lie_response_end_reasoning(
          view.id, model_id, view.created, valid ? view.text : "",
          valid ? view.bytes : 0, valid ? calls : NULL, &view.info,
          &state->sequence, state->text_started, state->tool_start_count,
          view.reasoning_content, view.reasoning_bytes,
          state->reasoning_started);
      json_object_put(calls);
      return (lie_http_replay_result){part ? LIE_HTTP_REPLAY_CHUNK
                                          : LIE_HTTP_REPLAY_ERROR,
                                      part, true};
    } else {
      return (lie_http_replay_result){.status = LIE_HTTP_REPLAY_WAIT};
    }
    return (lie_http_replay_result){part ? LIE_HTTP_REPLAY_CHUNK
                                        : LIE_HTTP_REPLAY_ERROR,
                                    part, false};
  }
}
