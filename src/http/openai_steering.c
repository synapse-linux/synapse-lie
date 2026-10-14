/* SPDX-License-Identifier: MIT */
#include "openai_steering.h"
#include "openai_route_api.h"
#include "openai_steering_wire.h"
#include "../output_json.h"
#include "lie/tools.h"
#include <llhttp.h>
#include <stdlib.h>

/* Optional LIE extension for a retained generation/choice. Admission
 * and snapshots only: this libuv thread never runs or waits for inference. */
void lie_http_stored_steering(connection *c,
                              const lie_http_stored_steering_view *r,
                              const char *id,
                              unsigned choice, bool explicit_choice) {
  if (r->choices > 1 && !explicit_choice) {
    lie_http_error_response(c, 409, "steering_choice_required");
    return;
  }
  if (choice >= r->choices) {
    lie_http_error_response(c, 400, "invalid_steering_choice");
    return;
  }
  if (choice && !r->steering_enabled) {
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
  if (r->method == HTTP_POST) {
    bool valid = false;
    oj_node *unique =
        r->body_size <= 2048 ? oj_parse(r->body, r->body_size) : NULL;
    json_object *root =
        unique ? lie_json_parse(r->body, r->body_size, &valid) : NULL;
    oj_free(unique);
    valid = valid && json_object_is_type(root, json_type_object) &&
            json_object_object_length(root) == 2;
    lie_steering_settings settings;
    if (valid)
      valid = lie_http_steering_settings_parse(root, &settings);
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
  lie_steering_schedule_info planned = {.abi_version =
                                            LIE_STEERING_SCHEDULE_ABI,
                                        .struct_bytes = sizeof(planned)};
  if (lie_job_steering_schedule_snapshot(job, &planned, NULL) != LIE_OK) {
    lie_http_error_response(c, 500, "steering_snapshot_unavailable");
    return;
  }
  json_object *out = lie_http_steering_snapshot_object(
      id, choice, ticket, &info, &planned);
  if (!out) {
    lie_http_error_response(c, 500, "allocation_failed");
    return;
  }
  char *body = lie_http_json_text(out);
  lie_http_respond(c, ticket ? 202 : 200, "application/json", body);
  free(body);
}
