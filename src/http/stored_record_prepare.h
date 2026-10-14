/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_STORED_RECORD_PREPARE_H
#define LIE_HTTP_STORED_RECORD_PREPARE_H

#include "lie/chat.h"
#include "lie/records.h"
#include "lie/worker.h"
#include <json-c/json.h>
#include <stdbool.h>
#include <stdint.h>

/* All input pointers are borrowed for this call. On success, the caller owns
 * the returned record reference and JSON options; on failure, neither escapes.
 * The input's automatic max_tokens value is restored before return. */
bool lie_http_stored_record_prepare(lie_records *records, lie_worker *worker,
                                    const char *request_id, int64_t created,
                                    bool responses, lie_chat_request *request,
                                    lie_core_request *input,
                                    const lie_generation_policy *policy,
                                    lie_record **record_out,
                                    json_object **options_out);

#endif
