/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_OPENAI_STEERING_WIRE_H
#define LIE_HTTP_OPENAI_STEERING_WIRE_H

#include "lie/worker.h"
#include <json-c/json.h>
#include <stdint.h>

/* Project an admitted job snapshot without borrowing transport state.
 * Caller owns the returned JSON object. */
json_object *lie_http_steering_snapshot_object(
    const char *id, unsigned choice, uint64_t ticket,
    const lie_job_steering_info *info,
    const lie_steering_schedule_info *planned);

#endif
