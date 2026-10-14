/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_TELEMETRY_H
#define LIE_HTTP_TELEMETRY_H

#include <json-c/json.h>
#include <stdbool.h>

typedef struct server server;

bool lie_http_init_metrics(server *s);
void lie_http_update_throughput(server *s, bool force);
json_object *lie_http_backend_json(server *s);
char *lie_http_llm_json(server *s);

#endif
