/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_CONTROL_H
#define LIE_AGENT_CONTROL_H
#include "agent.h"
#define LA_CONTROL_RESPONSE_LIMIT 4096u
typedef struct la_control la_control;
typedef json_object *(*la_control_handler)(void *, json_object *request);
int la_control_path(const char *root, const char *id, char out[108], la_error *);
la_control *la_control_open(const char *root, const char *id, la_control_handler, void *, la_error *);
void la_control_poll(la_control *);
void la_control_close(la_control *);
json_object *la_control_call(const char *root, const char *id, json_object *request,
                             unsigned timeout_ms, la_error *);
#endif
