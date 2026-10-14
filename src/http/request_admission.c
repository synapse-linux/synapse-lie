/* SPDX-License-Identifier: MIT */
#include "request_admission.h"
#include "openai_request_options.h"
#include <stdio.h>
#include <time.h>

lie_http_request_prepare_status lie_http_request_prepare(
    lie_http_request_state *state, const lie_chat_request *parsed,
    lie_worker *worker, const char *instance, uint64_t *request_counter,
    lie_core_request *input, lie_generation_policy *policy) {
  state->streaming = parsed->stream;
  state->include_usage = parsed->include_usage;
  state->logprobs = parsed->generation.logprobs != 0;
  state->wire_options = lie_http_stored_options(parsed, state->responses);
  if (state->wire_options && !json_object_object_length(state->wire_options)) {
    json_object_put(state->wire_options);
    state->wire_options = NULL;
  }
  state->buffer_tool_turn = parsed->tool_count != 0 ||
                            parsed->tool_choice != LIE_TOOLS_AUTO ||
                            (state->logprobs && parsed->stop_count);
  state->choice_count = parsed->choices;
  if (state->choice_count <= 1 &&
      (!state->streaming || state->buffer_tool_turn || state->responses)) {
    if (!lie_http_output_state_init(&state->output))
      return LIE_HTTP_REQUEST_ALLOCATION_FAILED;
  }

  snprintf(state->request_id, sizeof(state->request_id), "%s%s-%llu",
           state->responses ? "resp_" : "chatcmpl-", instance,
           (unsigned long long)++*request_counter);
  state->created = (int64_t)time(NULL);
  lie_chat_core_request(parsed, input);
  lie_generation_policy_init(policy);
  if (lie_core_generation_policy_snapshot(worker, policy, NULL) != LIE_OK)
    return LIE_HTTP_REQUEST_BACKEND_UNAVAILABLE;
  if (parsed->max_tokens > policy->max_output_tokens)
    return LIE_HTTP_REQUEST_OUTPUT_LIMIT;
  return LIE_HTTP_REQUEST_PREPARED;
}

int lie_http_request_submit(lie_http_request_state *state, lie_worker *worker,
                            const lie_core_request *input,
                            const lie_steering_schedule *steering) {
  int result = state->choice_count > 1
                   ? lie_core_submit_choices_steering(
                         worker, input, state->choice_count,
                         steering->count ? steering : NULL, &state->choices)
                   : lie_core_submit_steering(
                         worker, input, steering->count ? steering : NULL,
                         &state->job);
  if (!result && state->choices)
    state->job = lie_choices_job(state->choices, 0);
  return result;
}
