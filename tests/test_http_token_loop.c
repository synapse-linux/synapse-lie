/* SPDX-License-Identifier: MIT */
#include "token_loop_wire.h"
#include <assert.h>
#include <string.h>
static json_object *field(json_object *j, const char *name) {
  json_object *value = NULL;
  assert(json_object_object_get_ex(j, name, &value));
  return value;
}
static void project(lie_loop_info *i, bool retired, bool suffix) {
  i->last_job_retired = retired;
  i->last.active = suffix;
  lie_loop_info saved = *i;
  json_object *j = lie_http_loop_info_json(i);
  assert(j);
  json_object *last = field(j, "last");
  assert(json_object_get_boolean(field(last, "active_suffix")) == suffix);
  assert(json_object_get_boolean(field(last, "job_retired")) == retired);
  assert(json_object_get_boolean(field(last, "live_active_suffix")) ==
         (suffix && !retired));
  assert(json_object_get_uint64(field(j, "episodes")) == 3);
  assert(json_object_get_uint64(field(last, "period_tokens")) == 4);
  assert(json_object_get_uint64(field(last, "end_offset")) == 256);
  assert(!strcmp(json_object_get_string(field(last, "mode")), "report"));
  assert(!memcmp(&saved, i, sizeof(saved)));
  json_object_put(j);
}
int main(void) {
  lie_loop_info i;
  lie_loop_info_init(&i);
  assert(!lie_http_loop_info_json(NULL));
  lie_loop_info bad = i;
  bad.abi_version = LIE_TOKEN_LOOP_ABI;
  assert(!lie_http_loop_info_json(&bad));
  bad = i; --bad.struct_bytes;
  assert(!lie_http_loop_info_json(&bad));
  json_object *j = lie_http_loop_info_json(&i);
  assert(j && !field(j, "last"));
  json_object_put(j);
  i.episodes = 3;
  i.last_mode = LIE_LOOP_REPORT;
  i.policy.mode = LIE_LOOP_OFF; /* History keeps its admission policy. */
  i.last.period_tokens = 4;
  i.last.end_offset = 256;
  project(&i, false, true);
  project(&i, true, true); /* Retirement preserves the historical suffix. */
  project(&i, false, false);
  project(&i, true, false);
  return 0;
}
