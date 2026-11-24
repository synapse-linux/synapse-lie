/* SPDX-License-Identifier: MIT */
#include "connection_transport.h"
#include "server_internal.h"
#include "debug_witness.h"
#include "http_transport.h"
#include "openai_wire.h"
#include "openai_route_api.h"
#include "request_transport.h"
#include "actuator_api.h"
#include "telemetry.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_RESPONSE LIE_HTTP_MAX_RESPONSE
#define MAX_BODY LIE_CHAT_BODY_BYTES
#define MAX_HEADERS (16 * 1024)
#define MAX_CONNECTIONS 64

static void closed(uv_handle_t *h);
static void wrote(uv_write_t *w, int status) {
    connection *c=w->data;
    free(c->response); c->response=NULL; c->writing=false;
    if (status<0) lie_http_close_connection(c);
    lie_http_event_release(c);
    if (c->write_kind!=WRITE_STREAM) lie_http_close_connection(c);
    else if (!c->closing) lie_http_pump_job(c);
}
void lie_http_record_response(connection *c, int code) {
    size_t method=c->parser.method==HTTP_GET?0:c->parser.method==HTTP_POST?1:2;
    lie_http_telemetry_response(c->owner, method, code, c->started);
}
void lie_http_queue_write(connection *c, char *owned, size_t bytes, int kind) {
  if (owned && kind != WRITE_FINAL && strncmp(owned, "HTTP/", 5)) {
    owned = lie_http_decorate_wire(c, owned, true);
    bytes = owned ? strlen(owned) : 0;
  }
  if (!owned || c->closing || c->writing || bytes > MAX_RESPONSE) {
    free(owned);
    lie_http_close_connection(c);
    /* A pending uv_write still owns the event loan. Its callback releases
     * the ticket after the borrowed write has completed or failed. */
    if (!c->writing)
      lie_http_event_release(c);
    return;
  }
  c->response = owned;
  c->write_kind = kind;
  c->writing = true;
  c->write.data = c;
  uv_buf_t b = uv_buf_init(c->response, (unsigned)bytes);
  if (uv_write(&c->write, (uv_stream_t *)&c->tcp, &b, 1, wrote)) {
    free(c->response);
    c->response = NULL;
    c->writing = false;
    lie_http_close_connection(c);
    lie_http_event_release(c);
  }
}
void lie_http_begin_stream(connection *c, char *first, int kind, bool nosniff) {
  static const char before[] =
      "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; "
      "charset=utf-8\r\nConnection: close\r\nCache-Control: no-store\r\n";
  static const char option[] = "X-Content-Type-Options: nosniff\r\n";
  static const char after[] = "X-Accel-Buffering: no\r\n\r\n";
  if (!first || c->responded) {
    free(first);
    lie_http_close_connection(c);
    return;
  }
  const size_t a = sizeof(before) - 1, b = nosniff ? sizeof(option) - 1 : 0;
  const size_t z = sizeof(after) - 1, payload = strlen(first);
  const size_t prefix = a + b + z;
  if (payload > MAX_RESPONSE - prefix) {
    free(first);
    lie_http_close_connection(c);
    return;
  }
  char *wire = malloc(prefix + payload + 1);
  if (!wire) {
    free(first);
    lie_http_close_connection(c);
    return;
  }
  memcpy(wire, before, a);
  if (b)
    memcpy(wire + a, option, b);
  memcpy(wire + a + b, after, z);
  memcpy(wire + prefix, first, payload + 1);
  free(first);
  c->responded = true;
  lie_http_record_response(c, 200);
  lie_http_queue_write(c, wire, prefix + payload, kind);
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
  if (code == 200 && c->request.request_id[0] && !strcmp(type, "application/json")) {
    decorated = lie_http_decorate_wire(c, strdup(body), false);
    if (decorated)
      body = decorated;
  }
  size_t bytes = 0;
  char *response = lie_http_response_format(code, type, body, &bytes);
  free(decorated);
  if (!response) {
    lie_http_close_connection(c);
    return;
  }
  lie_http_record_response(c, code);
  lie_http_queue_write(c, response, bytes, WRITE_FINAL);
}
void lie_http_error_parameter(connection *c, int code, const char *key,
                              const char *message, const char *parameter) {
  char *body = lie_http_error_body(code, key, message, parameter);
  lie_http_respond(c, code, "application/json", body);
  free(body);
}
void lie_http_error_detail(connection *c, int code, const char *key,
                           const char *message) {
  lie_http_error_parameter(c, code, key, message, NULL);
}
void lie_http_error_response(connection *c, int code, const char *key) {
  lie_http_error_detail(c, code, key, lie_http_status_reason(code));
}
void lie_http_transport_expire(server *s, uint64_t now_ns) {
  for (connection *c = s->connections; c; c = c->next) {
    if (c->closing)
      continue;
    const uint64_t begin = c->input_done ? c->input_completed_ns : c->started;
    if (now_ns < begin || now_ns - begin < s->inference_timeout_ns)
      continue;
    /* A timed-out write may still own an event loan. Closing goes through
     * the existing asynchronous write/retirement path, never a direct free. */
    if (c->timeout_reported) {
      lie_http_close_connection(c);
      continue;
    }
    c->timeout_reported = true;
    const bool execution = c->request.job || c->request.await_cancel || c->request.replay;
    const char *phase = !c->input_done ? (c->headers_done ? "body" : "headers")
                                     : execution ? "inference" : "response";
    const uint64_t idle_ns = now_ns >= c->last_read_ns ? now_ns - c->last_read_ns : 0;
    char declared[32];
    if (c->body_length_known)
      snprintf(declared, sizeof(declared), "%" PRIu64, c->declared_body_bytes);
    else
      strcpy(declared, "null");
    fprintf(stderr,
        "{\"event\":\"http_timeout\",\"phase\":\"%s\","
        "\"connection_started_ns\":%" PRIu64 ",\"phase_elapsed_ns\":%" PRIu64 ","
        "\"receive_idle_ns\":%" PRIu64 ",\"limit_ns\":%" PRIu64 ","
        "\"wire_bytes\":%zu,\"body_bytes\":%zu,\"declared_body_bytes\":%s,"
        "\"response_started\":%s,\"management\":%s}\n",
        phase, c->started, now_ns - begin, idle_ns, s->inference_timeout_ns,
        c->wire_size, c->body_size, declared, c->responded ? "true" : "false",
        c->management ? "true" : "false");
    if (!c->input_done && !c->responded && !c->writing)
      lie_http_error_detail(c, 408, "request_receive_timeout",
                            "Request receipt exceeded the configured timeout");
    else
      lie_http_close_connection(c);
  }
}
static void route(connection *c) {
  char *query = strchr(c->url, '?');
  if (query) *query++ = 0;
  if (c->management) lie_http_route_actuator(c, query);
  else if (!strcmp(c->url, "/health/ready")) {
    if (c->parser.method != HTTP_GET) {
      lie_http_error_response(c, 405, "method_not_allowed");
      return;
    }
    if (query) {
      lie_http_error_response(c, 400, "invalid_query");
      return;
    }
    bool ready = lie_http_backend_ready(c->owner);
    lie_http_respond(c, ready ? 200 : 503, "application/json",
                     ready ? "{\"status\":\"UP\"}"
                           : "{\"status\":\"OUT_OF_SERVICE\"}");
  } else lie_http_route_openai(c, query);
}
static int on_url(llhttp_t *p, const char *data, size_t n) {
    connection *c = p->data;
    if (n >= sizeof(c->url) - c->url_size) { lie_http_error_response(c, 400, "target_too_long"); return HPE_USER; }
    memcpy(c->url + c->url_size, data, n); c->url_size += n; c->url[c->url_size] = 0; return 0;
}
static int on_header(llhttp_t *p, const char *data, size_t n) {
    (void)data; connection *c = p->data; c->headers_size += n;
    if (c->headers_size > MAX_HEADERS) { lie_http_error_response(c, 431, "headers_too_large"); return HPE_USER; } return 0;
}
static int on_headers(llhttp_t *p) {
    connection *c = p->data;
    c->headers_done = true;
    c->body_length_known = (p->flags & F_CONTENT_LENGTH) != 0;
    if (c->body_length_known) c->declared_body_bytes = p->content_length;
    if (p->upgrade) { lie_http_error_response(c, 400, "upgrade_unsupported"); return HPE_USER; }
    if (p->content_length > MAX_BODY) { lie_http_error_response(c, 413, "body_too_large"); return HPE_USER; }
    return 0;
}
static int on_body(llhttp_t *p, const char *data, size_t n) {
    connection *c=p->data;
    if (n>MAX_BODY-c->body_size) { lie_http_error_response(c,413,"body_too_large"); return HPE_USER; }
    size_t needed=c->body_size+n+1;
    if (needed>c->body_capacity) {
        size_t cap=c->body_capacity?c->body_capacity:4096;
        while (cap<needed) cap*=2;
        if (cap>MAX_BODY+1) cap=MAX_BODY+1;
        char *body=realloc(c->body,cap);
        if (!body) { lie_http_error_response(c,500,"allocation_failed"); return HPE_USER; }
        c->body=body; c->body_capacity=cap;
    }
    memcpy(c->body+c->body_size,data,n); c->body_size+=n; c->body[c->body_size]=0; return 0;
}
static int complete(llhttp_t *p) {
    connection *c=p->data;
    c->input_completed_ns=lie_monotonic_ns(); c->input_done=true;
    return HPE_PAUSED;
}
static void alloc_buffer(uv_handle_t *h, size_t suggested, uv_buf_t *b) {
    (void)h; (void)suggested; b->base = malloc(8192); b->len = b->base ? 8192 : 0;
}
static void read_data(uv_stream_t *stream, ssize_t n, const uv_buf_t *b) {
    connection *c = stream->data;
    if (n > 0) {
        if (c->input_done) { free(b->base); lie_http_close_connection(c); return; }
        c->last_read_ns = lie_monotonic_ns();
        c->wire_size += (size_t)n;
        if (c->wire_size > MAX_BODY + MAX_HEADERS + 2048) lie_http_error_response(c, 413, "request_too_large");
        else {
            llhttp_errno_t e = llhttp_execute(&c->parser, b->base, (size_t)n);
            if (e != HPE_OK && e != HPE_PAUSED && !c->responded) lie_http_error_response(c, 400, "invalid_http");
            else if (e==HPE_PAUSED && c->input_done && !c->responded) {
                const char *end=llhttp_get_error_pos(&c->parser);
                if (end && end<b->base+n) lie_http_error_response(c,400,"pipelining_unsupported");
                else route(c);
            }
        }
    } else if (n < 0) lie_http_close_connection(c);
    free(b->base);
}
static void closed(uv_handle_t *h) {
  connection *c = h->data;
  server *s = c->owner;
  if (--c->handles)
    return;
  if (c->writing || lie_http_event_has_loan(c))
    abort();
  lie_http_debug_request_end(c);
  lie_http_retire_request(&c->request, s->stopping);
  connection **p = &s->connections;
  while (*p && *p != c)
    p = &(*p)->next;
  if (*p)
    *p = c->next;
  --s->active;
  lie_http_telemetry_connections(s, s->active);
  free(c->body);
  free(c);
}
void lie_http_close_connection(connection *c) {
  if (c->closing)
    return;
  c->closing = true;
  lie_http_event_cancel(c);
  uv_read_stop((uv_stream_t *)&c->tcp);
  if (c->poll_initialized) {
    uv_poll_stop(&c->output_poll);
    uv_close((uv_handle_t *)&c->output_poll, closed);
  }
  for (unsigned i = 0; i < c->request.choice_count; ++i)
    if (c->choice_poll[i].initialized) {
      uv_poll_stop(&c->choice_poll[i].poll);
      uv_close((uv_handle_t *)&c->choice_poll[i].poll, closed);
      c->choice_poll[i].poll.data = c;
    }
  uv_close((uv_handle_t *)&c->tcp, closed);
}
static void accepted(uv_stream_t *stream, int status) {
    if (status < 0) return;
    listener *l = stream->data; server *s = l->owner;
    connection *c = calloc(1, sizeof(*c)); if (!c) return;
    if (uv_tcp_init(&s->loop, &c->tcp)) { free(c); return; }
    c->owner = s; c->management = l->management; c->started = lie_monotonic_ns(); c->tcp.data = c; c->handles=1;
    c->last_read_ns = c->started;
    c->next = s->connections; s->connections = c; ++s->active;
    if (uv_accept(stream, (uv_stream_t *)&c->tcp) || s->active > MAX_CONNECTIONS) { lie_http_close_connection(c); return; }
    lie_http_telemetry_connections(s, s->active);
    int send_bytes=16384; (void)uv_send_buffer_size((uv_handle_t *)&c->tcp,&send_bytes);
    (void)uv_tcp_nodelay(&c->tcp,1);
    llhttp_init(&c->parser, HTTP_REQUEST, &s->settings); c->parser.data = c;
    if (uv_read_start((uv_stream_t *)&c->tcp, alloc_buffer, read_data)) lie_http_close_connection(c);
}
void lie_http_transport_init(server *s) {
  llhttp_settings_init(&s->settings);
  s->settings.on_url = on_url;
  s->settings.on_header_field = on_header;
  s->settings.on_header_value = on_header;
  s->settings.on_headers_complete = on_headers;
  s->settings.on_body = on_body;
  s->settings.on_message_complete = complete;
}
int lie_http_transport_listen(server *s, const char *host, int port, bool management) {
    listener *l=management?&s->management:&s->api;
    l->owner = s; l->management = management;
    int rc = uv_tcp_init(&s->loop, &l->tcp); if (rc) return rc;
    l->tcp.data = l; struct sockaddr_storage address = {0};
    if (strchr(host, ':')) {
        struct sockaddr_in6 ipv6;
        rc = uv_ip6_addr(host, port, &ipv6); if (rc) return rc;
        memcpy(&address, &ipv6, sizeof(ipv6));
    } else {
        struct sockaddr_in ipv4;
        rc = uv_ip4_addr(host, port, &ipv4); if (rc) return rc;
        memcpy(&address, &ipv4, sizeof(ipv4));
    }
    /* IPv6 wildcard accepts IPv4-mapped addresses: publication requires ::. */
    rc = uv_tcp_bind(&l->tcp, (const struct sockaddr *)&address, 0); if (rc) return rc;
    return uv_listen((uv_stream_t *)&l->tcp, MAX_CONNECTIONS, accepted);
}
