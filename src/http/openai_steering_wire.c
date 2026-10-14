/* SPDX-License-Identifier: MIT */
#include "openai_steering_wire.h"
#include <stdio.h>

json_object *lie_http_steering_snapshot_object(
    const char *id, unsigned choice, uint64_t ticket,
    const lie_job_steering_info *info,
    const lie_steering_schedule_info *planned) {
  json_object *out = json_object_new_object(), *policy = NULL, *last = NULL;
  if (!out)
    return NULL;
  json_object_object_add(out, "object",
                         json_object_new_string("synapse-lie.steering"));
  json_object_object_add(out, "id", json_object_new_string(id));
  json_object_object_add(out, "choice", json_object_new_int64(choice));
  if (ticket)
    json_object_object_add(out, "ticket", json_object_new_uint64(ticket));
  json_object_object_add(out, "pending", json_object_new_boolean(info->pending));
  json_object_object_add(out, "submitted",
                         json_object_new_uint64(info->submitted));
  json_object_object_add(out, "completed",
                         json_object_new_uint64(info->completed));
  json_object *requested = NULL;
  if (info->submitted) {
    requested = json_object_new_object();
    json_object_object_add(requested, "ffn",
                           json_object_new_double(info->requested.ffn));
    json_object_object_add(requested, "attention",
                           json_object_new_double(info->requested.attention));
  }
  json_object_object_add(out, "requested", requested);
  if (info->completed) {
    last = json_object_new_object();
    json_object_object_add(last, "ticket",
                           json_object_new_uint64(info->completed));
    json_object_object_add(last, "status", json_object_new_int(info->status));
    json_object_object_add(last, "applied_position",
                           info->status == LIE_OK
                               ? json_object_new_uint64(info->applied_position)
                               : NULL);
    json_object_object_add(last, "error",
                           info->error[0] ? json_object_new_string(info->error)
                                         : NULL);
  }
  json_object_object_add(out, "last_result", last);
  if (info->policy_ready) {
    policy = json_object_new_object();
    char scope[65], image[65];
    for (unsigned i = 0; i < 32; ++i) {
      snprintf(scope + 2 * i, 3, "%02x", info->combined_scope[i]);
      snprintf(image + 2 * i, 3, "%02x", info->semantic_scope[i]);
    }
    json_object_object_add(policy, "ffn",
                           json_object_new_double(info->policy.settings.ffn));
    json_object_object_add(
        policy, "attention",
        json_object_new_double(info->policy.settings.attention));
    json_object_object_add(
        policy, "completed_positions",
        json_object_new_uint64(info->policy.completed_positions));
    json_object_object_add(policy, "history_epochs",
                           json_object_new_uint64(info->policy.history_epochs));
    json_object_object_add(policy, "combined_scope_sha256",
                           json_object_new_string(scope));
    json_object_object_add(policy, "image_scope_sha256",
                           json_object_new_string(image));
  }
  json_object_object_add(out, "policy", policy);
  json_object *schedule = NULL;
  if (planned->count) {
    schedule = json_object_new_object();
    json_object *steps = json_object_new_array();
    json_object_object_add(schedule, "count",
                           json_object_new_uint64(planned->count));
    json_object_object_add(schedule, "completed",
                           json_object_new_uint64(planned->completed));
    json_object_object_add(schedule, "applied",
                           json_object_new_uint64(planned->applied));
    json_object_object_add(schedule, "terminal",
                           json_object_new_boolean(planned->terminal));
    for (size_t i = 0; i < planned->count; ++i) {
      json_object *row = json_object_new_object();
      json_object_object_add(row, "position",
                             json_object_new_uint64(planned->steps[i].position));
      json_object_object_add(
          row, "ffn", json_object_new_double(planned->steps[i].settings.ffn));
      json_object_object_add(
          row, "attention",
          json_object_new_double(planned->steps[i].settings.attention));
      json_object_object_add(
          row, "attempted",
          json_object_new_boolean(planned->results[i].attempted));
      json_object_object_add(
          row, "applied", json_object_new_boolean(planned->results[i].applied));
      json_object_object_add(
          row, "status",
          planned->results[i].attempted || planned->terminal
              ? json_object_new_int(planned->results[i].status)
              : NULL);
      json_object_object_add(
          row, "actual_position",
          planned->results[i].attempted
              ? json_object_new_uint64(planned->results[i].actual_position)
              : NULL);
      json_object_array_add(steps, row);
    }
    json_object_object_add(schedule, "steps", steps);
  }
  json_object_object_add(out, "schedule", schedule);
  return out;
}
