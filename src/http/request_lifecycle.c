/* SPDX-License-Identifier: MIT */
#include "request_lifecycle.h"
#include "stored_lifecycle.h"
#include "lie/choices.h"
#include "lie/records.h"
#include <string.h>
#include <time.h>

bool lie_http_request_terminal_failure(lie_http_request_state *request,
                                       const lie_job_info *info) {
  if (info->finish == LIE_FINISH_STOP || info->finish == LIE_FINISH_LENGTH)
    return false;
  if (request->choices)
    lie_choices_cancel(request->choices);
  return true;
}

bool lie_http_request_begin_replay(lie_http_request_state *request,
                                   lie_records *records, const char *id,
                                   const lie_http_stored_route_view *stored,
                                   int64_t after) {
  if (!request || !records || !id || !stored ||
      strlen(id) >= sizeof(request->request_id))
    return false;
  lie_record *record = lie_records_get(records, id, (int64_t)time(NULL));
  if (!record)
    return false;
  /* Wire decoration belongs to this observer, never to the stored owner. */
  json_object *options = NULL;
  if (!stored->options ||
      json_object_deep_copy(stored->options, &options, NULL) || !options) {
    json_object_put(options);
    lie_record_release(record);
    return false;
  }
  json_object_object_add(options, "store",
                         json_object_new_boolean(stored->store));
  json_object_object_add(options, "background",
                         json_object_new_boolean(stored->background));
  request->record = record;
  request->replay = true;
  request->replay_state.event = &request->delivery.event;
  request->responses = true;
  request->streaming = true;
  request->replay_after = after;
  lie_record_view view;
  lie_record_snapshot(record, &view);
  memcpy(request->request_id, id, strlen(id) + 1);
  request->created = view.created;
  const lie_core_request *input = lie_record_input(record);
  request->buffer_tool_turn = input->chat.tool_count ||
                              input->tool_choice != LIE_TOOLS_AUTO ||
                              (input->stop_count && input->generation.logprobs);
  request->wire_options = options;
  return true;
}

lie_http_cancel_status lie_http_request_cancel_stored(
    lie_http_request_state *request, lie_records *records, const char *id,
    lie_record *record) {
  if (!request || !records || !id || !record)
    return LIE_HTTP_CANCEL_MISSING;
  lie_record *observer = lie_records_get(records, id, (int64_t)time(NULL));
  if (!observer)
    return LIE_HTTP_CANCEL_MISSING;
  if (!lie_record_cancel(record)) {
    lie_record_release(observer);
    return LIE_HTTP_CANCEL_REFUSED;
  }
  request->record = observer;
  request->await_cancel = true;
  lie_record_pump(record);
  return LIE_HTTP_CANCEL_STARTED;
}

void lie_http_retire_request(lie_http_request_state *request,
                             bool server_stopping) {
  if (request->stored)
    lie_http_stored_detach(request->stored, server_stopping);
  if (request->record)
    lie_record_release(request->record);
  if (request->choices)
    lie_choices_release(request->choices);
  else if (!request->record && request->job)
    lie_job_release(request->job);
  json_object_put(request->wire_options);
  for (unsigned i = 0; i < request->choice_count; ++i) {
    lie_http_output_state_dispose(&request->choice[i].output);
    json_object_put(request->choice[i].completion);
  }
  lie_http_output_state_dispose(&request->output);
}
