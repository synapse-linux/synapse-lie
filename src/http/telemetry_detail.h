/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_TELEMETRY_DETAIL_H
#define LIE_HTTP_TELEMETRY_DETAIL_H
#include "telemetry.h"
/* Same reactor owner and snapshot/update order; no sockets or new state. */
void lie_http_telemetry_detail_update(lie_http_telemetry_view *view, bool force);
void lie_http_telemetry_detail_json(lie_http_telemetry_view *view, json_object *root);
json_object *lie_http_throughput_json(const lie_throughput_info *info);
#endif
