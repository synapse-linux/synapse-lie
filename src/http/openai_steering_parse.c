/* SPDX-License-Identifier: MIT */
#include "openai_steering.h"
#include "../output_json.h"
#include <math.h>

bool lie_http_steering_settings_parse(json_object *row,
                                      lie_steering_settings *settings) {
  lie_steering_settings_init(settings, true);
  const char *keys[] = {"ffn", "attention"};
  float *values[] = {&settings->ffn, &settings->attention};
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
  return true;
}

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
        (i && steps[i - 1].position >= steps[i].position) ||
        !lie_http_steering_settings_parse(row, &steps[i].settings))
      return false;
  }
  *plan = (lie_steering_schedule){LIE_STEERING_SCHEDULE_ABI, sizeof(*plan),
                                  count, steps};
  return true;
}
