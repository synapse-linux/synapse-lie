/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_OPENAI_PUMP_H
#define LIE_HTTP_OPENAI_PUMP_H

#include "http_transport.h"
#include "request_event.h"

/* Borrowed for one synchronous pump call. Flag pointers observe transport
 * changes made by close/write operations before returning event credit. */
typedef struct {
  lie_http_request_state *request;
  const char *model_id;
  const bool *closing, *writing, *responded;
} lie_http_pump_view;

#endif
