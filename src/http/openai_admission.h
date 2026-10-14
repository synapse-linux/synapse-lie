/* SPDX-License-Identifier: MIT */
#ifndef LIE_HTTP_OPENAI_ADMISSION_H
#define LIE_HTTP_OPENAI_ADMISSION_H
#include <stdbool.h>
struct connection;
/* Returns false after sending an admission error; true owns an admitted job. */
bool lie_http_admit_chat(struct connection *c);
/* Transport-owned OpenAI error projection, with default reason when message is
 * NULL. */
void lie_http_error_parameter(struct connection *c, int code, const char *key,
                              const char *message, const char *parameter);
#endif
