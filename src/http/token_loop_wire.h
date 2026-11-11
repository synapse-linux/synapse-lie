/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_TOKEN_LOOP_WIRE_H
#define LIE_HTTP_TOKEN_LOOP_WIRE_H
#include "lie/token_loop.h"
#include <json-c/json.h>
const char *lie_http_loop_mode_name(lie_loop_mode);
/* Additive projection of an authoritative tagged snapshot; never reads jobs. */
json_object *lie_http_loop_info_json(const lie_loop_info *);
#endif
