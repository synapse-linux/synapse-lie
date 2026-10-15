/* SPDX-License-Identifier: MIT */
#include "lie/choices.h"
#include "lie/metrics.h"
#include "lie/model_config.h"
#include "lie/records.h"
#include "lie/responses.h"
#include "lie/state.h"
#include "lie/tools.h"
#include "lie/wire.h"
#include "lie/worker.h"
#include "http/server_internal.h"
#include "http/event_delivery.h"
#include "http/debug_witness.h"
#include "http/http_transport.h"
#include "http/openai_wire.h"
#include "http/openai_route_api.h"
#include "http/request_transport.h"
#include "http/response.h"
#include "http/server_options.h"
#include "http/stored_lifecycle.h"
#include "http/actuator_api.h"
#include "http/telemetry.h"
#include <json-c/json.h>
#include <fcntl.h>
#include <llhttp.h>
#include <poll.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <uv.h>

#define MAX_RESPONSE LIE_HTTP_MAX_RESPONSE
#define MAX_BODY LIE_CHAT_BODY_BYTES
#define MAX_HEADERS (16 * 1024)
#define MAX_CONNECTIONS 64
#define TIMEOUT_NS UINT64_C(5000000000)

static void closed(uv_handle_t *h);
lie_http_telemetry_view lie_http_server_telemetry_view(server *s) {
  return (lie_http_telemetry_view){.metrics=s->metrics, .telemetry=&s->telemetry,
                                   .worker=s->worker, .model_id=s->model_id,
                                   .started=s->started, .max_active=s->max_active,
                                   .stopping=s->stopping};
}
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
static void route(connection *c) {
  char *query = strchr(c->url, '?');
  if (query) *query++ = 0;
  if (c->management) lie_http_route_actuator(c, query);
  else lie_http_route_openai(c, query);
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
    connection *c=p->data; c->input_done=true; return HPE_PAUSED;
}
static void alloc_buffer(uv_handle_t *h, size_t suggested, uv_buf_t *b) {
    (void)h; (void)suggested; b->base = malloc(8192); b->len = b->base ? 8192 : 0;
}
static void read_data(uv_stream_t *stream, ssize_t n, const uv_buf_t *b) {
    connection *c = stream->data;
    if (n > 0) {
        if (c->input_done) { free(b->base); lie_http_close_connection(c); return; }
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
    c->next = s->connections; s->connections = c; ++s->active;
    if (uv_accept(stream, (uv_stream_t *)&c->tcp) || s->active > MAX_CONNECTIONS) { lie_http_close_connection(c); return; }
    lie_http_telemetry_connections(s, s->active);
    int send_bytes=16384; (void)uv_send_buffer_size((uv_handle_t *)&c->tcp,&send_bytes);
    (void)uv_tcp_nodelay(&c->tcp,1);
    llhttp_init(&c->parser, HTTP_REQUEST, &s->settings); c->parser.data = c;
    if (uv_read_start((uv_stream_t *)&c->tcp, alloc_buffer, read_data)) lie_http_close_connection(c);
}
static void tick(uv_timer_t *timer) {
  server *s = timer->data;
  uint64_t now_ns = lie_monotonic_ns();
  lie_http_telemetry_tick(s, now_ns);
  for (connection *c = s->connections; c; c = c->next)
    if (now_ns - c->started >= ((c->request.job || c->request.await_cancel || c->request.replay)
                                    ? s->inference_timeout_ns
                                    : TIMEOUT_NS))
      lie_http_close_connection(c);
  for (connection *c = s->connections; c; c = c->next)
    if (c->request.replay)
      lie_http_pump_replay(c);
  lie_http_stored_tick(s, now_ns);
}
static void worker_event(uv_poll_t *poll, int status, int events) {
  (void)events;
  server *s = poll->data;
  if (status < 0)
    abort();
  lie_worker_drain(s->worker);
  for (connection *c = s->connections; c; c = c->next)
    if (c->request.job || c->request.await_cancel || c->request.replay)
      lie_http_pump_job(c);
  lie_worker_info info;
  lie_worker_snapshot(s->worker, &info);
  lie_http_telemetry_worker_event(s, &info);
  if (s->stopping && info.state == LIE_STOPPED &&
      !uv_is_closing((uv_handle_t *)poll)) {
    uv_poll_stop(poll);
    uv_close((uv_handle_t *)poll, NULL);
  }
}
static void close_handle(uv_handle_t *handle, void *data) {
  server *s = data;
  if (s && s->worker_poll_initialized &&
      handle == (uv_handle_t *)&s->worker_poll)
    return;
  if (s && lie_http_stored_owns_handle(s, handle))
    return;
  if (!uv_is_closing(handle))
    uv_close(handle, NULL);
}
static void shutdown_server(uv_signal_t *signal, int number) {
  (void)number;
  server *s = signal->data;
  if (s->stopping)
    return;
  s->stopping = true;
  if (s->worker)
    lie_worker_stop(s->worker);
  for (connection *c = s->connections; c; c = c->next)
    lie_http_close_connection(c);
  lie_http_stored_shutdown(s);
  uv_walk(&s->loop, close_handle, s);
}
static int start_listener(server *s, listener *l, const char *host, int port, bool management) {
    l->owner = s; l->management = management;
    int rc = uv_tcp_init(&s->loop, &l->tcp); if (rc) return rc;
    l->tcp.data = l; struct sockaddr_in address;
    rc = uv_ip4_addr(host, port, &address); if (rc) return rc;
    rc = uv_tcp_bind(&l->tcp, (const struct sockaddr *)&address, 0); if (rc) return rc;
    return uv_listen((uv_stream_t *)&l->tcp, MAX_CONNECTIONS, accepted);
}
int main(int argc, char **argv) {
  lie_http_server_options parsed;
  int cli_result = lie_http_server_options_parse(argc, argv, &parsed);
  if (cli_result >= 0)
    return cli_result;
  const char *host = parsed.host, *management_host = parsed.management_host;
  const char *model_id = parsed.model_id;
  int port = parsed.port, management_port = parsed.management_port;
  int timeout_ms = parsed.timeout_ms;
  bool debug_timings = parsed.debug_timings;
  bool diagnostics = parsed.diagnostics;
  bool debug_pipeline = parsed.debug_pipeline;
  bool debug_loops = parsed.debug_loops;
  bool debug_completions = parsed.debug_completions;
  lie_loop_options loop_options = parsed.loop_options;
  lie_worker_options options = parsed.options;
  lie_generation_policy generation_policy = parsed.generation_policy;
  lie_prefill_options prefill = parsed.prefill;
  lie_steering_model_options steering = parsed.steering;
  lie_records_options record_options = parsed.record_options;
  server s = {0};
  s.debug_request_fd = -1;
  s.records = lie_records_create(&record_options);
  if (!s.records)
    return 1;
  if (parsed.debug_request_dir) {
    s.debug_request_fd = open(parsed.debug_request_dir,
        O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    struct stat st;
    if (s.debug_request_fd < 0 || fstat(s.debug_request_fd, &st) ||
        !S_ISDIR(st.st_mode) || st.st_uid != geteuid() || (st.st_mode & 077)) {
      fputs("Debug request directory must exist, be owner-only, and belong to the server user\n",
            stderr);
      if (s.debug_request_fd >= 0)
        close(s.debug_request_fd);
      lie_records_destroy(s.records);
      return 2;
    }
  }
  s.started = lie_monotonic_ns();
  s.model_id = model_id;
  s.max_active = options.max_active;
  lie_http_telemetry_configure(&s, debug_timings, debug_pipeline,
                               debug_loops, debug_completions, diagnostics);
  s.inference_timeout_ns = (uint64_t)timeout_ms * 1000000;
  snprintf(s.instance, sizeof(s.instance), "%ld-%llu", (long)getpid(),
           (unsigned long long)s.started);
  s.metrics = lie_metrics_create(NULL, NULL);
  if (!s.metrics || !lie_http_init_metrics(&s) || uv_loop_init(&s.loop)) {
    lie_records_destroy(s.records);
    lie_metrics_destroy(s.metrics);
    if (s.debug_request_fd >= 0)
      close(s.debug_request_fd);
    return 1;
  }
  llhttp_settings_init(&s.settings);
  s.settings.on_url = on_url;
  s.settings.on_header_field = on_header;
  s.settings.on_header_value = on_header;
  s.settings.on_headers_complete = on_headers;
  s.settings.on_body = on_body;
  s.settings.on_message_complete = complete;
  int rc = start_listener(&s, &s.api, host, port, false);
  if (!rc)
    rc = start_listener(&s, &s.management, management_host, management_port,
                        true);
  if (rc) {
    fprintf(stderr, "Listener startup failed: %s\n", uv_strerror(rc));
    uv_walk(&s.loop, close_handle, NULL);
    uv_run(&s.loop, UV_RUN_DEFAULT);
    uv_loop_close(&s.loop);
    lie_records_destroy(s.records);
    lie_metrics_destroy(s.metrics);
    if (s.debug_request_fd >= 0)
      close(s.debug_request_fd);
    return 1;
  }
  uv_timer_init(&s.loop, &s.timer);
  s.timer.data = &s;
  uv_timer_start(&s.timer, tick, 0, 250);
  uv_signal_init(&s.loop, &s.interrupt);
  s.interrupt.data = &s;
  uv_signal_start(&s.interrupt, shutdown_server, SIGINT);
  uv_signal_init(&s.loop, &s.terminate);
  s.terminate.data = &s;
  uv_signal_start(&s.terminate, shutdown_server, SIGTERM);
  if (options.model_path) {
    s.steering_enabled=steering.file!=NULL;
    s.worker = lie_core_create_prefill(&options,&prefill,steering.file?&steering:NULL);
    if(s.worker&&lie_core_set_loop_policy(s.worker,&loop_options,NULL)!=LIE_OK)lie_worker_stop(s.worker);
    if(s.worker&&diagnostics&&lie_core_diagnostics_enable(s.worker,true,NULL)!=LIE_OK)
      lie_worker_stop(s.worker);
    if (s.worker && lie_core_set_generation_policy(s.worker, &generation_policy,
                                                   NULL) != LIE_OK) {
      lie_worker_stop(s.worker);
    }
    rc = s.worker
             ? uv_poll_init(&s.loop, &s.worker_poll, lie_worker_fd(s.worker))
             : UV_ENOMEM;
    if (!rc) {
      s.worker_poll_initialized = true;
      s.worker_poll.data = &s;
      rc = uv_poll_start(&s.worker_poll, UV_READABLE, worker_event);
    }
    if (rc) {
      fprintf(stderr, "Worker startup failed: %s\n", uv_strerror(rc));
      if (s.worker)
        lie_worker_stop(s.worker);
      uv_walk(&s.loop, close_handle, NULL);
      uv_run(&s.loop, UV_RUN_DEFAULT);
      if (s.worker) {
        for (;;) {
          lie_worker_info info;
          lie_worker_snapshot(s.worker, &info);
          if (info.state == LIE_STOPPED)
            break;
          struct pollfd fd = {lie_worker_fd(s.worker), POLLIN, 0};
          (void)poll(&fd, 1, -1);
          lie_worker_drain(s.worker);
        }
        lie_worker_destroy(s.worker);
      }
      uv_loop_close(&s.loop);
      lie_metrics_destroy(s.metrics);
      if (s.debug_request_fd >= 0)
        close(s.debug_request_fd);
      return 1;
    }
  }
  printf("API http://%s:%d management http://%s:%d backend=%s\n", host, port,
         management_host, management_port,
         s.worker ? lie_backend_name() : "unavailable");
  fflush(stdout);
  uv_run(&s.loop, UV_RUN_DEFAULT);
  rc = uv_loop_close(&s.loop);
  lie_records_destroy(s.records);
  if (s.worker) {
    lie_worker_info info;
    lie_worker_snapshot(s.worker, &info);
    if (info.error[0]) {
      fprintf(stderr, "Worker failed: %s\n", info.error);
      rc = -1;
    }
    lie_worker_destroy(s.worker);
  }
  lie_metrics_destroy(s.metrics);
  if(s.debug_request_fd>=0)close(s.debug_request_fd);
  return rc ? 1 : 0;
}
