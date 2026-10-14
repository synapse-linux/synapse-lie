/* SPDX-License-Identifier: MIT */
#include "openai_steering.h"
#include "../output_json.h"
#include "server_internal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

bool lie_http_steering_plan_parse(
    const char *body, size_t body_size, lie_worker *worker, json_object *root,
    lie_steering_step steps[LIE_STEERING_SCHEDULE_MAX],
    lie_steering_schedule *plan) {
  json_object *array = NULL;
  if (!json_object_object_get_ex(root, "dir_steering_plan", &array))
    return true;
  /* Reject duplicate keys before json-c normalization, including the field
   * itself. */
  oj_node *unique = oj_parse(body, body_size);
  if (!unique)
    return false;
  oj_free(unique);
  if (!json_object_is_type(array, json_type_array))
    return false;
  size_t count = json_object_array_length(array);
  if (!count || count > LIE_STEERING_SCHEDULE_MAX)
    return false;
  lie_worker_info wi;
  lie_worker_snapshot(worker, &wi);
  for (size_t i = 0; i < count; ++i) {
    json_object *row = json_object_array_get_idx(array, i), *position = NULL;
    if (!json_object_is_type(row, json_type_object) ||
        json_object_object_length(row) != 3 ||
        !json_object_object_get_ex(row, "position", &position) ||
        !json_object_is_type(position, json_type_int) ||
        json_object_get_int64(position) < 0)
      return false;
    steps[i].position = json_object_get_uint64(position);
    if (steps[i].position >= wi.model.context_tokens ||
        (i && steps[i - 1].position >= steps[i].position))
      return false;
    lie_steering_settings_init(&steps[i].settings, true);
    const char *keys[] = {"ffn", "attention"};
    float *values[] = {&steps[i].settings.ffn, &steps[i].settings.attention};
    for (unsigned k = 0; k < 2; ++k) {
      json_object *v = NULL;
      if (!json_object_object_get_ex(row, keys[k], &v) ||
          (!json_object_is_type(v, json_type_int) &&
           !json_object_is_type(v, json_type_double)))
        return false;
      double x = json_object_get_double(v);
      if (!isfinite(x) || fabs(x) > 100)
        return false;
      *values[k] = (float)(x == 0 ? 0 : x);
    }
  }
  *plan = (lie_steering_schedule){LIE_STEERING_SCHEDULE_ABI, sizeof(*plan),
                                  count, steps};
  return true;
}
/* Optional LIE extension for a retained generation/choice. Admission
 * and snapshots only: this libuv thread never runs or waits for inference. */
void lie_http_stored_steering(connection *c, stored_request *r, const char *id,
                              unsigned choice, bool explicit_choice) {
  if (r->choices > 1 && !explicit_choice) {
    lie_http_error_response(c, 409, "steering_choice_required");
    return;
  }
  if (choice >= r->choices) {
    lie_http_error_response(c, 400, "invalid_steering_choice");
    return;
  }
  if (choice && !c->owner->steering_enabled) {
    lie_http_error_response(c, 501, "steering_unavailable");
    return;
  }
  lie_job *job =
      choice ? r->steering_choices[choice] : lie_record_job(r->record);
  if (!job) {
    lie_http_error_response(c, 409, "steering_job_unavailable");
    return;
  }
  uint64_t ticket = 0;
  if (c->parser.method == HTTP_POST) {
    bool valid = false;
    oj_node *unique =
        c->body_size <= 2048 ? oj_parse(c->body, c->body_size) : NULL;
    json_object *root =
        unique ? lie_json_parse(c->body, c->body_size, &valid) : NULL;
    oj_free(unique);
    lie_steering_settings settings;
    lie_steering_settings_init(&settings, true);
    valid = valid && json_object_is_type(root, json_type_object) &&
            json_object_object_length(root) == 2;
    const char *keys[] = {"ffn", "attention"};
    float *values[] = {&settings.ffn, &settings.attention};
    for (unsigned i = 0; valid && i < 2; ++i) {
      json_object *v = NULL;
      json_object_object_get_ex(root, keys[i], &v);
      if (!json_object_is_type(v, json_type_int) &&
          !json_object_is_type(v, json_type_double)) {
        valid = false;
        break;
      }
      double x = json_object_get_double(v);
      valid = isfinite(x) && fabs(x) <= 100;
      if (valid)
        *values[i] = (float)(x == 0 ? 0 : x);
    }
    json_object_put(root);
    if (!valid) {
      lie_http_error_response(c, 400, "invalid_steering_scales");
      return;
    }
    lie_error error = {0};
    lie_status status =
        lie_job_change_steering(job, &settings, &ticket, &error);
    if (status != LIE_OK) {
      int code = status == LIE_UNSUPPORTED      ? 501
                 : status == LIE_INVALID        ? 400
                 : status == LIE_BACKEND_FAILED ? 500
                                                : 409;
      lie_http_error_detail(c, code,
                            status == LIE_UNSUPPORTED ? "steering_unavailable"
                            : status == LIE_RESOURCE_LIMIT
                                ? "steering_change_pending"
                                : "steering_change_refused",
                            error.message);
      return;
    }
  }
  lie_job_steering_info info = {.abi_version = LIE_JOB_STEERING_ABI,
                                .struct_bytes = sizeof(info)};
  if (lie_job_steering_snapshot(job, &info, NULL) != LIE_OK) {
    lie_http_error_response(c, 500, "steering_snapshot_unavailable");
    return;
  }
  json_object *out = json_object_new_object(), *policy = NULL, *last = NULL;
  json_object_object_add(out, "object",
                         json_object_new_string("synapse-lie.steering"));
  json_object_object_add(out, "id", json_object_new_string(id));
  json_object_object_add(out, "choice", json_object_new_int64(choice));
  if (ticket)
    json_object_object_add(out, "ticket", json_object_new_uint64(ticket));
  json_object_object_add(out, "pending", json_object_new_boolean(info.pending));
  json_object_object_add(out, "submitted",
                         json_object_new_uint64(info.submitted));
  json_object_object_add(out, "completed",
                         json_object_new_uint64(info.completed));
  json_object *requested = NULL;
  if (info.submitted) {
    requested = json_object_new_object();
    json_object_object_add(requested, "ffn",
                           json_object_new_double(info.requested.ffn));
    json_object_object_add(requested, "attention",
                           json_object_new_double(info.requested.attention));
  }
  json_object_object_add(out, "requested", requested);
  if (info.completed) {
    last = json_object_new_object();
    json_object_object_add(last, "ticket",
                           json_object_new_uint64(info.completed));
    json_object_object_add(last, "status", json_object_new_int(info.status));
    json_object_object_add(last, "applied_position",
                           info.status == LIE_OK
                               ? json_object_new_uint64(info.applied_position)
                               : NULL);
    json_object_object_add(last, "error",
                           info.error[0] ? json_object_new_string(info.error)
                                         : NULL);
  }
  json_object_object_add(out, "last_result", last);
  if (info.policy_ready) {
    policy = json_object_new_object();
    char scope[65], image[65];
    for (unsigned i = 0; i < 32; ++i) {
      snprintf(scope + 2 * i, 3, "%02x", info.combined_scope[i]);
      snprintf(image + 2 * i, 3, "%02x", info.semantic_scope[i]);
    }
    json_object_object_add(policy, "ffn",
                           json_object_new_double(info.policy.settings.ffn));
    json_object_object_add(
        policy, "attention",
        json_object_new_double(info.policy.settings.attention));
    json_object_object_add(
        policy, "completed_positions",
        json_object_new_uint64(info.policy.completed_positions));
    json_object_object_add(policy, "history_epochs",
                           json_object_new_uint64(info.policy.history_epochs));
    json_object_object_add(policy, "combined_scope_sha256",
                           json_object_new_string(scope));
    json_object_object_add(policy, "image_scope_sha256",
                           json_object_new_string(image));
  }
  json_object_object_add(out, "policy", policy);
  lie_steering_schedule_info planned = {.abi_version =
                                            LIE_STEERING_SCHEDULE_ABI,
                                        .struct_bytes = sizeof(planned)};
  if (lie_job_steering_schedule_snapshot(job, &planned, NULL) != LIE_OK) {
    json_object_put(out);
    lie_http_error_response(c, 500, "steering_snapshot_unavailable");
    return;
  }
  json_object *schedule = NULL;
  if (planned.count) {
    schedule = json_object_new_object();
    json_object *steps = json_object_new_array();
    json_object_object_add(schedule, "count",
                           json_object_new_uint64(planned.count));
    json_object_object_add(schedule, "completed",
                           json_object_new_uint64(planned.completed));
    json_object_object_add(schedule, "applied",
                           json_object_new_uint64(planned.applied));
    json_object_object_add(schedule, "terminal",
                           json_object_new_boolean(planned.terminal));
    for (size_t i = 0; i < planned.count; ++i) {
      json_object *row = json_object_new_object();
      json_object_object_add(row, "position",
                             json_object_new_uint64(planned.steps[i].position));
      json_object_object_add(
          row, "ffn", json_object_new_double(planned.steps[i].settings.ffn));
      json_object_object_add(
          row, "attention",
          json_object_new_double(planned.steps[i].settings.attention));
      json_object_object_add(
          row, "attempted",
          json_object_new_boolean(planned.results[i].attempted));
      json_object_object_add(
          row, "applied", json_object_new_boolean(planned.results[i].applied));
      json_object_object_add(
          row, "status",
          planned.results[i].attempted || planned.terminal
              ? json_object_new_int(planned.results[i].status)
              : NULL);
      json_object_object_add(
          row, "actual_position",
          planned.results[i].attempted
              ? json_object_new_uint64(planned.results[i].actual_position)
              : NULL);
      json_object_array_add(steps, row);
    }
    json_object_object_add(schedule, "steps", steps);
  }
  json_object_object_add(out, "schedule", schedule);
  char *body = lie_http_json_text(out);
  lie_http_respond(c, ticket ? 202 : 200, "application/json", body);
  free(body);
}
