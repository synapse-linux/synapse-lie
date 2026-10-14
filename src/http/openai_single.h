/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_OPENAI_SINGLE_H
#define LIE_HTTP_OPENAI_SINGLE_H

typedef struct connection connection;

/* Delivers one OpenAI choice; transport and write lifetime stay in server.c. */
void lie_http_pump_single(connection *c);

#endif
