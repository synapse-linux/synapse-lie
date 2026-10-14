/* SPDX-License-Identifier: MIT */
#include "stored_record_prepare.h"
#include "openai_request_options.h"
#include <string.h>

bool lie_http_stored_record_prepare(lie_records *records, lie_worker *worker,
                                    const char *request_id, int64_t created,
                                    bool responses, lie_chat_request *request,
                                    lie_core_request *input,
                                    const lie_generation_policy *policy,
                                    lie_record **record_out,
                                    json_object **options_out) {
  json_object *source = NULL, *instructions = NULL;
  if (responses) {
    json_object_object_get_ex(request->json_owner, "lie_response", &source);
    json_object_object_get_ex(source, "instructions", &instructions);
  }
  unsigned auto_limit = input->max_tokens;
  if (!input->max_tokens) {
    lie_core_info core_info;
    lie_core_snapshot(worker, &core_info);
    input->max_tokens = core_info.model.context_tokens - 1 <
                                policy->max_output_tokens
                            ? core_info.model.context_tokens - 1
                            : policy->max_output_tokens;
  }
  lie_record *record = lie_records_insert(records, request_id, created, input,
                                          instructions ? 1 : 0,
                                          request->background);
  input->max_tokens = auto_limit;
  if (!record)
    return false;
  json_object *options = lie_http_stored_options(request, responses);
  size_t options_charge =
      options ? strlen(json_object_to_json_string_ext(
                           options, JSON_C_TO_STRING_PLAIN)) *
                        8 +
                    8192
              : 0;
  if (!options || !lie_record_charge(record, options_charge)) {
    lie_records_delete(records, request_id);
    lie_record_release(record);
    json_object_put(options);
    return false;
  }
  *record_out = record;
  *options_out = options;
  return true;
}
