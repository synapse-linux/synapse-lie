/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_OPENAI_CHOICES_H
#define LIE_HTTP_OPENAI_CHOICES_H
#include "openai_pump.h"
#include <uv.h>
struct connection;

/* Multiple-choice OpenAI output runs on the server's libuv thread. */
void lie_http_choice_event(uv_poll_t *poll, int status, int events);
void lie_http_pump_choices(struct connection *connection,
                           lie_http_pump_view view);
#endif
