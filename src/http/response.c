/* SPDX-License-Identifier: MIT */
#include "server_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_RESPONSE LIE_HTTP_MAX_RESPONSE
#define MAX_TEXT MAX_RESPONSE /* Independent byte bound; storage grows on demand. */

bool lie_http_output_append(char **p, size_t *capacity, size_t *used,
                          const char *text, size_t bytes) {
  if (bytes > MAX_TEXT - *used)
    return false;
  size_t want = *used + bytes + 1;
  if (want > *capacity) {
    size_t next = *capacity ? *capacity : 4096;
    while (next < want)
      next *= 2;
    if (next > MAX_TEXT + 1)
      next = MAX_TEXT + 1;
    char *q = realloc(*p, next);
    if (!q)
      return false;
    *p = q;
    *capacity = next;
  }
  if (bytes)
    memcpy(*p + *used, text, bytes);
  *used += bytes;
  (*p)[*used] = 0;
  return true;
}
char *lie_http_json_text(json_object *j) {
    char *s = strdup(json_object_to_json_string_ext(j, JSON_C_TO_STRING_PLAIN));
    json_object_put(j); return s;
}
static const char *reason(int code) {
  switch (code) {
  case 200:
    return "OK";
  case 202:
    return "Accepted";
  case 501:
    return "Not Implemented";
  case 400:
    return "Bad Request";
  case 404:
    return "Not Found";
  case 409:
    return "Conflict";
  case 405:
    return "Method Not Allowed";
  case 413:
    return "Content Too Large";
  case 431:
    return "Request Header Fields Too Large";
  case 429:
    return "Too Many Requests";
  case 500:
    return "Internal Server Error";
  case 502:
    return "Bad Gateway";
  case 503:
    return "Service Unavailable";
  default:
    return "Error";
  }
}
void lie_http_respond(connection *c, int code, const char *type,
                    const char *body) {
  if (c->responded || uv_is_closing((uv_handle_t *)&c->tcp))
    return;
  c->responded = true;
  uv_read_stop((uv_stream_t *)&c->tcp);
  if (!body || strlen(body) > MAX_RESPONSE) {
    code = 500;
    type = "application/json";
    body = "{\"error\":\"response_unavailable\"}";
  }
  char *decorated = NULL;
  if (code == 200 && c->request_id[0] && !strcmp(type, "application/json")) {
    decorated = lie_http_decorate_wire(c, strdup(body), false);
    if (decorated)
      body = decorated;
  }
  size_t length = strlen(body), cap = length + 512;
  char *response = malloc(cap);
  if (!response) {
    free(decorated);
    lie_http_close_connection(c);
    return;
  }
  int h = snprintf(
      response, cap,
      "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: "
      "%zu\r\nConnection: close\r\nCache-Control: "
      "no-store\r\nX-Content-Type-Options: nosniff\r\nContent-Security-Policy: "
      "default-src 'none'; style-src 'unsafe-inline'; script-src "
      "'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'\r\n\r\n",
      code, reason(code), type, length);
  if (h < 0 || (size_t)h >= cap || length >= cap - (size_t)h) {
    free(decorated);
    free(response);
    lie_http_close_connection(c);
    return;
  }
  memcpy(response + h, body, length);
  free(decorated);
  lie_http_record_response(c, code);
  lie_http_queue_write(c, response, (size_t)h + length, WRITE_FINAL);
}
void lie_http_error_parameter(connection *c, int code, const char *key,
                              const char *message, const char *parameter) {
    if (!message) message = reason(code);
    json_object *j=json_object_new_object(), *e=json_object_new_object();
    json_object_object_add(e,"type",json_object_new_string(code>=500?"server_error":"invalid_request_error"));
    json_object_object_add(e,"param",parameter?json_object_new_string(parameter):NULL);
    json_object_object_add(e,"code",json_object_new_string(key));
    json_object_object_add(e,"message",json_object_new_string(message));
    json_object_object_add(j,"error",e);
    char *body=lie_http_json_text(j); lie_http_respond(c,code,"application/json",body); free(body);
}
void lie_http_error_detail(connection *c, int code, const char *key, const char *message) {
    lie_http_error_parameter(c,code,key,message,NULL);
}
void lie_http_error_response(connection *c, int code, const char *key) { lie_http_error_detail(c,code,key,reason(code)); }
char *lie_http_wire_join(char *a, char *b) {
  if (!a || !b) {
    free(a);
    free(b);
    return NULL;
  }
  size_t n = strlen(a), m = strlen(b);
  char *out = m <= MAX_RESPONSE - n ? malloc(n + m + 1) : NULL;
  if (out) {
    memcpy(out, a, n);
    memcpy(out + n, b, m + 1);
  }
  free(a);
  free(b);
  return out;
}
void lie_http_job_error(connection *c, const lie_job_info *info) {
    bool invalid=info->finish==LIE_FINISH_INVALID;
    lie_http_error_detail(c,invalid?400:503,invalid?"invalid_request":"inference_failed",
                 info->error[0]?info->error:"inference_failed");
}
