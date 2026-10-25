/* SPDX-License-Identifier: MIT */
#include "mcp_internal.h"
#include "mcp_headers.h"
#include <arpa/inet.h>
#include <ctype.h>
#include <math.h>
#include <openssl/crypto.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

typedef struct http_exchange http_exchange;
typedef struct {
  CURLM *multi, *watch_multi;
  http_exchange *watch, *ordinary;
  uint64_t retired_progress;
  char *url, *token, *ca;
  bool loopback, expired, closing, close_failed;
  char session[1025];
  la_mcp_headers *tools;
} http_peer;
typedef struct {
  http_exchange *exchange;
  CURL *easy;
  struct curl_slist *headers;
  char *body, *json;
  size_t bytes, header_bytes;
  unsigned header_lines;
  long status;
  unsigned mime;
  bool added, done, ack, deleting, type_seen, session_seen;
  char session[1025];
  CURLcode code;
  int64_t deadline;
} transfer;
struct http_exchange {
  la_mcp_transport *transport;
  http_peer *peer;
  CURLM *multi;
  transfer primary, auxiliary[8];
  json_object *response, *outgoing[8], *server_ids[8];
  unsigned queued, started_auxiliary, notices;
  uint64_t active;
  bool failed, initializing, skip_lf, first_line, progress_seen;
  bool watching, legacy_get;
  char event[65];
  char *line, *data;
  size_t line_bytes, data_bytes, input_bytes;
  double progress;
  int64_t deadline;
  la_tick tick;
  void *tick_context;
  la_error error;
};
static void fail(http_exchange *x, const char *text) {
  if (!x->failed) la_fail(&x->error, "%s", text);
  x->failed = true;
}
static bool running(http_exchange *x) {
  if (x->tick && !x->tick(x->tick_context)) { x->transport->cancelled = true; fail(x, "MCP HTTP request cancelled"); return false; }
  if (la_monotonic_ms() >= x->deadline) { x->transport->timed_out = true; fail(x, "MCP HTTP request deadline exceeded"); return false; }
  return !x->failed;
}
static bool modern_error(json_object *o) {
  json_object *code = la_mcp_field(la_mcp_field(o, "error"), "code");
  if (!json_object_is_type(code, json_type_int)) return false;
  int64_t value = json_object_get_int64(code); return value == -32020 || value == -32021 || value == -32022;
}
static bool request_id(json_object *id) {
  if (json_object_is_type(id, json_type_int)) return json_object_get_int64(id) >= -INT64_C(9007199254740991) && json_object_get_int64(id) <= INT64_C(9007199254740991);
  return json_object_is_type(id, json_type_string) && json_object_get_string_len(id) <= 128 &&
    strlen(json_object_get_string(id)) == (size_t)json_object_get_string_len(id);
}
static int packet(http_exchange *x, json_object *o) {
  const char *rpc = la_string(o, "jsonrpc"), *method = la_string(o, "method");
  json_object *id = la_mcp_field(o, "id"), *params = la_mcp_field(o, "params"), *unused = NULL;
  bool has_id = json_object_object_get_ex(o, "id", &unused), has_method = json_object_object_get_ex(o, "method", &unused);
  if (!json_object_is_type(o, json_type_object) || !rpc || strcmp(rpc, "2.0")) goto invalid;
  if (has_method && !has_id && ++x->notices > 256) goto invalid;
  json_object *subscription_id = NULL;
  bool subscription_tag = json_object_object_get_ex(la_mcp_field(params, "_meta"), "io.modelcontextprotocol/subscriptionId", &subscription_id);
  if (!x->watching && x->transport->modern && (subscription_tag || (method && !strcmp(method, "notifications/subscriptions/acknowledged")))) goto invalid;
  if (!x->watching && x->transport->modern && x->transport->subscription.state == LA_MCP_WATCH_ACTIVE && method &&
      (!strcmp(method, "notifications/tools/list_changed") || !strcmp(method, "notifications/resources/list_changed") ||
       !strcmp(method, "notifications/prompts/list_changed") || !strcmp(method, "notifications/resources/updated"))) goto invalid;
  int watched = x->watching ? la_mcp_subscription_packet(x->transport, o, &x->error) : 0;
  if (watched < 0) { x->failed = true; return -1; }
  if (watched) return 0;
  if (x->watching && !x->legacy_get) goto invalid;
  if (has_method) {
    if (!method || !*method || strlen(method) > 128 || (params && !json_object_is_type(params, json_type_object)) ||
        la_mcp_field(o, "result") || la_mcp_field(o, "error") || (x->response && x->transport->modern)) goto invalid;
    if (has_id) {
      if (x->transport->modern || x->queued == 8 || !request_id(id)) goto invalid;
      for (unsigned i = 0; i < x->queued; ++i) if (json_object_equal(id, x->server_ids[i])) goto invalid;
      json_object *reply = json_object_new_object();
      json_object_object_add(reply, "jsonrpc", json_object_new_string("2.0"));
      json_object_object_add(reply, "id", json_object_get(id));
      if (!strcmp(method, "ping")) json_object_object_add(reply, "result", json_object_new_object());
      else {
        json_object *error = json_object_new_object();
        json_object_object_add(error, "code", json_object_new_int(-32601));
        json_object_object_add(error, "message", json_object_new_string("Client method is not supported"));
        json_object_object_add(reply, "error", error);
      }
      x->server_ids[x->queued] = json_object_get(id); x->outgoing[x->queued++] = reply; return 0;
    }
    if (strncmp(method, "notifications/", 14)) goto invalid;
    if (!strcmp(method, "notifications/progress")) {
      json_object *token = la_mcp_field(params, "progressToken"), *progress = la_mcp_field(params, "progress"), *total = la_mcp_field(params, "total");
      http_exchange *owner = x;
      if (x->legacy_get) {
        if (json_object_is_type(token, json_type_int) && json_object_get_int64(token) > 0 &&
            json_object_get_uint64(token) <= x->peer->retired_progress) return 0;
        owner = x->peer->ordinary;
      }
      if (!owner || !owner->active || owner->response || !json_object_is_type(token, json_type_int) || json_object_get_uint64(token) != owner->active ||
          (!json_object_is_type(progress, json_type_int) && !json_object_is_type(progress, json_type_double))) goto invalid;
      double value = json_object_get_double(progress);
      if (!isfinite(value) || value < 0 || (owner->progress_seen && value <= owner->progress)) goto invalid;
      if (total && ((!json_object_is_type(total, json_type_int) && !json_object_is_type(total, json_type_double)) ||
          !isfinite(json_object_get_double(total)) || json_object_get_double(total) < 0)) goto invalid;
      owner->progress_seen = true; owner->progress = value;
    }
    if (x->transport->notification && x->transport->notification(x->transport->notification_context, method, params, &x->error)) { x->failed = true; return -1; }
    return 0;
  }
  bool probe_error = x->transport->probing && x->primary.status == 400 && modern_error(o) && !has_id;
  if ((!probe_error && (!has_id || !json_object_is_type(id, json_type_int) || json_object_get_uint64(id) != x->active)) ||
      !x->active || x->response) goto invalid;
  json_object *result = NULL, *error = NULL;
  bool has_result = json_object_object_get_ex(o, "result", &result), has_error = json_object_object_get_ex(o, "error", &error);
  if (has_result == has_error || (has_result && !json_object_is_type(result, json_type_object)) ||
      (has_error && (!json_object_is_type(error, json_type_object) || !json_object_is_type(la_mcp_field(error, "code"), json_type_int) || !la_string(error, "message")))) goto invalid;
  if (x->primary.status >= 400 && !has_error) goto invalid;
  x->response = json_object_get(o); return 0;
invalid:
  fail(x, "MCP HTTP message violates the selected profile, correlation or bound"); return -1;
}
static int sse_line(http_exchange *x) {
  char *line = x->line; size_t n = x->line_bytes;
  if (x->first_line) {
    x->first_line = false;
    if (n >= 3 && !memcmp(line, "\xef\xbb\xbf", 3)) { line += 3; n -= 3; }
  }
  if (!n) {
    if (x->data_bytes) {
      if (*x->event && strcmp(x->event, "message")) { fail(x, "Unsupported MCP SSE event type"); return -1; }
      size_t bytes = x->data_bytes;
      if (bytes && x->data[bytes-1] == '\n') --bytes;
      if (bytes) {
        la_error error = {{0}}; json_object *o = la_json(x->data, bytes, &error);
        if (!o) { fail(x, "Malformed JSON in MCP SSE data"); return -1; }
        int rc = packet(x, o); json_object_put(o); if (rc) return -1;
      }
    }
    x->data_bytes = 0; x->event[0] = 0; return 0;
  }
  if (line[0] == ':') return 0;
  char *colon = memchr(line, ':', n); size_t key = colon ? (size_t)(colon-line) : n;
  const char *value = colon ? colon+1 : line+n; size_t bytes = colon ? n-key-1 : 0;
  if (bytes && *value == ' ') { ++value; --bytes; }
  if (key == 4 && !memcmp(line, "data", 4)) {
    if (bytes+1 > LA_MCP_FRAME_LIMIT-x->data_bytes) { fail(x, "MCP SSE data exceeds its frame bound"); return -1; }
    memcpy(x->data+x->data_bytes, value, bytes); x->data_bytes += bytes; x->data[x->data_bytes++] = '\n';
  } else if (key == 5 && !memcmp(line, "event", 5)) {
    if (bytes > 64 || memchr(value, 0, bytes)) { fail(x, "Invalid MCP SSE event name"); return -1; }
    memcpy(x->event, value, bytes); x->event[bytes] = 0;
  }
  /* id/retry are framing data only. This component never replays a POST or
   * resumes a stream with Last-Event-ID after an uncertain dispatch. */
  return 0;
}
static size_t body_callback(char *data, size_t size, size_t count, void *opaque) {
  transfer *q = opaque; http_exchange *x = q->exchange; size_t n = size*count;
  if (x->failed || n > 2u*1024u*1024u-x->input_bytes) { fail(x, "MCP HTTP input exceeds its aggregate bound"); return 0; }
  x->input_bytes += n;
  if (q->ack) { if (n) fail(x, "MCP notification/response acknowledgement must have an empty body"); return 0; }
  if (q->deleting) return n;
  if (q->status < 400 && q->mime != 1 && q->mime != 2) { fail(x, "MCP HTTP response has an unsupported content type"); return 0; }
  if (q->mime != 2 || q->status >= 400) {
    if (n > LA_MCP_FRAME_LIMIT-q->bytes) { fail(x, "MCP HTTP JSON response exceeds its frame bound"); return 0; }
    memcpy(q->json+q->bytes, data, n); q->bytes += n; return n;
  }
  for (size_t i = 0; i < n; ++i) {
    unsigned char c = (unsigned char)data[i];
    if (x->skip_lf) { x->skip_lf = false; if (c == '\n') continue; }
    if (c == '\r' || c == '\n') {
      if (sse_line(x)) return 0;
      x->line_bytes = 0; x->skip_lf = c == '\r';
    } else {
      if (x->line_bytes == LA_MCP_FRAME_LIMIT) { fail(x, "MCP SSE line exceeds its bound"); return 0; }
      x->line[x->line_bytes++] = (char)c;
    }
  }
  return n;
}
static size_t header_callback(char *data, size_t size, size_t count, void *opaque) {
  transfer *q = opaque; http_exchange *x = q->exchange; size_t n = size*count;
  q->header_bytes += n;
  if (q->header_bytes > 65536 || ++q->header_lines > 256 || n > 8192 || memchr(data, 0, n)) { fail(x, "MCP HTTP response headers exceed their bound"); return 0; }
  char line[8193]; memcpy(line, data, n); line[n] = 0;
  if (!strncmp(line, "HTTP/", 5)) {
    if (sscanf(line, "%*s %ld", &q->status) != 1) { fail(x, "Malformed MCP HTTP status line"); return 0; }
    q->type_seen = q->session_seen = false; q->mime = 0; q->session[0] = 0; return n;
  }
  char *colon = strchr(line, ':'); if (!colon) return n;
  *colon = 0; char *value = colon+1; while (*value == ' ' || *value == '\t') ++value;
  size_t bytes = strlen(value); while (bytes && (value[bytes-1] == '\r' || value[bytes-1] == '\n' || value[bytes-1] == ' ' || value[bytes-1] == '\t')) value[--bytes] = 0;
  if (!strcasecmp(line, "Content-Type")) {
    if (q->type_seen) { fail(x, "MCP HTTP content type is ambiguous"); return 0; }
    q->type_seen = true; char *semi = strchr(value, ';'); if (semi) *semi = 0;
    bytes = strlen(value); while (bytes && (value[bytes-1] == ' ' || value[bytes-1] == '\t')) value[--bytes] = 0;
    q->mime = !strcasecmp(value, "application/json") ? 1 : !strcasecmp(value, "text/event-stream") ? 2 : 0;
  } else if (!strcasecmp(line, "Mcp-Session-Id") && !x->transport->modern) {
    if (q->session_seen || !bytes || bytes > 1024) { fail(x, "Invalid or ambiguous MCP session header"); return 0; }
    for (size_t i = 0; i < bytes; ++i) if ((unsigned char)value[i] < 33 || (unsigned char)value[i] > 126) { fail(x, "Invalid MCP session header value"); return 0; }
    q->session_seen = true; memcpy(q->session, value, bytes+1);
  }
  return n;
}
static void cleanup_transfer(transfer *q) {
  if (q->easy && q->added) (void)curl_multi_remove_handle(q->exchange->multi, q->easy);
  if (q->easy) curl_easy_cleanup(q->easy);
  la_mcp_header_list_free(q->headers); free(q->body); free(q->json);
  OPENSSL_cleanse(q->session, sizeof(q->session)); q->easy = NULL; q->headers = NULL; q->body = q->json = NULL;
}
static int create_transfer(http_exchange *x, transfer *q, json_object *body, bool ack, bool deleting) {
  q->exchange = x; q->ack = ack; q->deleting = deleting; http_peer *h = x->peer; la_error *e = &x->error;
  if (x->watching && ack) q->deadline = la_monotonic_ms()+1000;
  q->easy = curl_easy_init();
  if (!q->easy) goto fail;
  if (la_mcp_header_add(&q->headers, "Accept", "application/json, text/event-stream", false, e) ||
      la_mcp_header_add(&q->headers, "Content-Type", "application/json", false, e) ||
      la_mcp_header_add(&q->headers, "MCP-Protocol-Version", x->transport->modern ? "2026-07-28" : "2025-11-25", false, e)) goto fail;
  if (h->token) {
    size_t n = strlen(h->token); char *value = malloc(n+8); if (!value) goto fail;
    memcpy(value, "Bearer ", 7); memcpy(value+7, h->token, n+1);
    int rc = la_mcp_header_add(&q->headers, "Authorization", value, false, e); OPENSSL_cleanse(value, n+7); free(value); if (rc) goto fail;
  }
  if (!x->transport->modern) {
    const char *session = *h->session ? h->session : x->initializing && x->primary.session_seen ? x->primary.session : NULL;
    if (session && la_mcp_header_add(&q->headers, "Mcp-Session-Id", session, false, e)) goto fail;
  }
  if (x->transport->modern && body) {
    const char *method = la_string(body, "method"); json_object *params = la_mcp_field(body, "params");
    if (!method || la_mcp_header_add(&q->headers, "Mcp-Method", method, false, e)) goto fail;
    if (!strcmp(method, "tools/call") || !strcmp(method, "prompts/get") || !strcmp(method, "resources/read")) {
      const char *name = la_string(params, !strcmp(method, "resources/read") ? "uri" : "name");
      if (!name || !*name || la_mcp_header_add(&q->headers, "Mcp-Name", name, true, e)) goto fail;
      if (!strcmp(method, "tools/call") && la_mcp_headers_call(h->tools, name, la_mcp_field(params, "arguments"), &q->headers, e)) goto fail;
    }
  }
  size_t bytes = 0; const char *text = body ? json_object_to_json_string_length(body, JSON_C_TO_STRING_PLAIN, &bytes) : "";
  if (!text || bytes >= LA_MCP_FRAME_LIMIT || !(q->body = strdup(text))) goto fail;
  if (!ack && !deleting && !(q->json = malloc(LA_MCP_FRAME_LIMIT+1))) goto fail;
#define SET(option, value) do { if (curl_easy_setopt(q->easy, option, value) != CURLE_OK) goto fail; } while (0)
  SET(CURLOPT_URL, h->url); SET(CURLOPT_PROTOCOLS_STR, "http,https"); SET(CURLOPT_FOLLOWLOCATION, 0L);
  /* A reused connection that closes without response bytes can make libcurl
   * resend a buffered POST internally. MCP calls may already have had effects.
   * Fresh, non-reusable connections exclude that stale-connection retry path. */
  SET(CURLOPT_FRESH_CONNECT, 1L); SET(CURLOPT_FORBID_REUSE, 1L);
  /* HTTP/1.1 also excludes HTTP/2 REFUSED_STREAM/GOAWAY replay decisions. */
  SET(CURLOPT_HTTP_VERSION, CURL_HTTP_VERSION_1_1);
  SET(CURLOPT_HTTPHEADER, q->headers); SET(CURLOPT_POSTFIELDS, q->body); SET(CURLOPT_POSTFIELDSIZE_LARGE, (curl_off_t)bytes);
  if (deleting) SET(CURLOPT_CUSTOMREQUEST, "DELETE");
  SET(CURLOPT_HEADERFUNCTION, header_callback); SET(CURLOPT_HEADERDATA, q);
  SET(CURLOPT_WRITEFUNCTION, body_callback); SET(CURLOPT_WRITEDATA, q);
  SET(CURLOPT_NOSIGNAL, 1L); SET(CURLOPT_CONNECTTIMEOUT_MS, 3000L);
  SET(CURLOPT_SSL_VERIFYPEER, 1L); SET(CURLOPT_SSL_VERIFYHOST, 2L);
  if (h->ca) SET(CURLOPT_CAINFO, h->ca);
  if (h->loopback) SET(CURLOPT_PROXY, "");
  SET(CURLOPT_USERAGENT, "synapse-lie-agent/" LA_VERSION);
  SET(CURLOPT_PRIVATE, q);
  if (x->legacy_get && q == &x->primary) SET(CURLOPT_HTTPGET, 1L);
#undef SET
  return 0;
fail:
  if (!*e->text) la_fail(e, "Cannot construct bounded MCP HTTP request");
  return -1;
}
static int add_transfer(http_exchange *x, transfer *q) {
  if (curl_multi_add_handle(x->multi, q->easy) != CURLM_OK) { fail(x, "Cannot admit MCP HTTP transfer"); return -1; }
  q->added = true; return 0;
}
static void completions(http_exchange *x) {
  int remaining; CURLMsg *message;
  while ((message = curl_multi_info_read(x->multi, &remaining))) {
    if (message->msg != CURLMSG_DONE) continue;
    transfer *q = NULL; (void)curl_easy_getinfo(message->easy_handle, CURLINFO_PRIVATE, &q);
    if (!q || q->exchange != x) { fail(x, "MCP HTTP completion has an unrelated owner"); continue; }
    q->done = true; q->code = message->data.result;
    (void)curl_easy_getinfo(q->easy, CURLINFO_RESPONSE_CODE, &q->status);
    if (q != &x->primary && (q->code != CURLE_OK || q->status != 202)) fail(x, "MCP legacy response POST was not acknowledged");
  }
}
static bool auxiliary_done(const http_exchange *x) {
  if (x->started_auxiliary != x->queued) return false;
  for (unsigned i = 0; i < x->queued; ++i) if (!x->auxiliary[i].done) return false;
  return true;
}
static int poll_http(la_mcp_transport *, unsigned, la_error *);
static int drive(http_exchange *x) {
  for (;;) {
    if (!running(x)) return -1;
    int active;
    la_error notification_error = {{0}};
    (void)poll_http(x->transport, 0, &notification_error);
    if (curl_multi_perform(x->multi, &active) != CURLM_OK) { fail(x, "MCP HTTP progress failed"); return -1; }
    completions(x);
    if (x->failed) return -1;
    while (x->started_auxiliary < x->queued) {
      unsigned at = x->started_auxiliary++;
      if (create_transfer(x, &x->auxiliary[at], x->outgoing[at], true, false) || add_transfer(x, &x->auxiliary[at])) { x->failed = true; return -1; }
    }
    if (x->response && x->primary.mime == 2 && !x->primary.done) {
      (void)curl_multi_remove_handle(x->multi, x->primary.easy); x->primary.added = false; x->primary.done = true; x->primary.code = CURLE_OK;
    }
    if (x->primary.done && auxiliary_done(x)) return 0;
    int fds;
    if (curl_multi_poll(x->multi, NULL, 0, 10, &fds) != CURLM_OK) { fail(x, "MCP HTTP poll failed"); return -1; }
  }
}
static void exchange_free(http_exchange *x) {
  cleanup_transfer(&x->primary);
  for (unsigned i = 0; i < 8; ++i) { cleanup_transfer(&x->auxiliary[i]); json_object_put(x->outgoing[i]); json_object_put(x->server_ids[i]); }
  int messages; while (curl_multi_info_read(x->multi, &messages)) {}
  json_object_put(x->response); free(x->line); free(x->data); free(x);
}
static http_exchange *exchange_new(la_mcp_transport *t, unsigned timeout, la_tick tick, void *context) {
  http_exchange *x = calloc(1, sizeof(*x)); if (!x) return NULL;
  x->transport = t; x->peer = t->context; x->multi = x->peer->multi;
  x->deadline = la_monotonic_ms()+timeout; x->tick = tick; x->tick_context = context; x->first_line = true;
  x->line = malloc(LA_MCP_FRAME_LIMIT+1); x->data = malloc(LA_MCP_FRAME_LIMIT+1);
  if (!x->line || !x->data) { exchange_free(x); return NULL; }
  return x;
}
static int stop_http(la_mcp_transport *t, la_error *e) {
  http_peer *h = t->context;
  if (h->watch) { exchange_free(h->watch); h->watch = NULL; }
  (void)e; return 0;
}
static int start_http(la_mcp_transport *t, json_object *request, unsigned timeout, la_error *e) {
  (void)timeout;
  http_peer *h = t->context;
  if (h->watch) { la_fail(e, "Stop the previous MCP HTTP notification stream first"); return -1; }
  http_exchange *x = exchange_new(t, 1, NULL, NULL);
  if (!x) { la_fail(e, "Cannot allocate MCP HTTP notification stream"); return -1; }
  x->multi = h->watch_multi; x->watching = true; x->legacy_get = !t->modern;
  x->deadline = INT64_MAX; x->active = t->subscription.id;
  if (create_transfer(x, &x->primary, request, false, false) || add_transfer(x, &x->primary)) {
    *e = x->error; exchange_free(x); return -1;
  }
  h->watch = x; return 0;
}
static int poll_http(la_mcp_transport *t, unsigned wait_ms, la_error *e) {
  http_peer *h = t->context; http_exchange *x = h->watch;
  if (!x) {
    if (t->subscription.state == LA_MCP_WATCH_FAILED) { la_fail(e, "MCP HTTP notification stream is unavailable"); return -1; }
    return 0;
  }
  x->input_bytes = 0; x->notices = 0;
  if (wait_ms) {
    int fds;
    if (curl_multi_poll(x->multi, NULL, 0, (int)wait_ms, &fds) != CURLM_OK) fail(x, "MCP HTTP notification poll failed");
  }
  int active;
  if (curl_multi_perform(x->multi, &active) != CURLM_OK) fail(x, "MCP HTTP notification progress failed");
  completions(x);
  while (!x->failed && x->started_auxiliary < x->queued) {
    unsigned at = x->started_auxiliary++;
    if (create_transfer(x, &x->auxiliary[at], x->outgoing[at], true, false) || add_transfer(x, &x->auxiliary[at])) x->failed = true;
  }
  for (unsigned i = 0; i < x->started_auxiliary; ++i)
    if (!x->auxiliary[i].done && la_monotonic_ms() >= x->auxiliary[i].deadline) fail(x, "MCP legacy notification response acknowledgement timed out");
  if (x->legacy_get && x->primary.status == 200 && x->primary.mime == 2 && t->subscription.state == LA_MCP_WATCH_STARTING)
    t->subscription.state = LA_MCP_WATCH_ACTIVE;
  if (x->legacy_get && x->primary.session_seen && *h->session && strcmp(x->primary.session, h->session)) fail(x, "MCP notification peer changed the live session identifier");
  if (x->legacy_get && x->primary.done && x->primary.status == 405 && x->primary.code == CURLE_OK) {
    t->subscription.state = LA_MCP_WATCH_UNSUPPORTED; (void)stop_http(t, e); return 0;
  }
  if (x->primary.status == 401 || x->primary.status == 403 || (x->legacy_get && *h->session && x->primary.status == 404)) {
    t->poisoned = true; if (x->primary.status == 404) h->expired = true;
    fail(x, "MCP HTTP notification authorization/session is unavailable");
  }
  if (x->primary.done && !x->failed) {
    if (!x->legacy_get && !x->primary.bytes && x->primary.mime != 2) fail(x, "MCP HTTP subscription has no response envelope");
    else if (!x->legacy_get && x->primary.mime != 2 && x->primary.bytes) {
      la_error ignored = {{0}}; json_object *o = la_json(x->primary.json, x->primary.bytes, &ignored);
      if (!o || packet(x, o)) fail(x, "MCP HTTP subscription returned an invalid JSON error");
      json_object_put(o);
    }
    if (t->subscription.state != LA_MCP_WATCH_ENDED && t->subscription.state != LA_MCP_WATCH_UNSUPPORTED)
      fail(x, "MCP HTTP notification stream closed without graceful completion");
  }
  if (!x->failed && (t->subscription.state == LA_MCP_WATCH_ENDED || t->subscription.state == LA_MCP_WATCH_UNSUPPORTED)) {
    (void)stop_http(t, e); return 0;
  }
  if (x->failed) {
    *e = x->error; t->subscription.state = LA_MCP_WATCH_FAILED; (void)stop_http(t, e); return -1;
  }
  if (x->legacy_get && x->queued && auxiliary_done(x)) {
    for (unsigned i = 0; i < x->queued; ++i) {
      cleanup_transfer(&x->auxiliary[i]); memset(&x->auxiliary[i], 0, sizeof(x->auxiliary[i]));
      json_object_put(x->outgoing[i]); json_object_put(x->server_ids[i]); x->outgoing[i] = x->server_ids[i] = NULL;
    }
    x->queued = x->started_auxiliary = 0;
  }
  return 0;
}
static int exchange_http(la_mcp_transport *t, json_object *request, unsigned timeout,
                            la_tick tick, void *context, json_object **response, la_error *e) {
  *response = NULL; t->timed_out = t->cancelled = t->legacy_probe = false;
  http_exchange *x = exchange_new(t, timeout, tick, context);
  if (!x) { la_fail(e, "Cannot allocate MCP HTTP exchange"); return -1; }
  x->active = json_object_get_uint64(la_mcp_field(request, "id"));
  const char *method = la_string(request, "method"); x->initializing = method && !strcmp(method, "initialize");
  int rc = -1; bool started = false;
  if (!running(x) || create_transfer(x, &x->primary, request, !x->active, false)) goto done;
  t->busy = true;
  if (add_transfer(x, &x->primary)) goto done;
  started = true; t->phase = LA_MCP_SENT; x->peer->ordinary = x;
  if (drive(x)) goto done;
  transfer *q = &x->primary;
  if (q->status == 401 || q->status == 403 || (!t->modern && *x->peer->session && q->status == 404)) {
    t->poisoned = true; x->peer->expired = q->status == 404;
  }
  if (q->code != CURLE_OK) { fail(x, "MCP HTTP transport ended without a complete response"); goto done; }
  if (!x->active) {
    if (q->status != 202 || q->bytes) { fail(x, "MCP notification POST was not acknowledged"); goto done; }
    rc = 0; goto done;
  }
  if (!x->response && (q->mime != 2 || q->status >= 400)) {
    la_error ignored = {{0}}; json_object *o = q->bytes ? la_json(q->json, q->bytes, &ignored) : NULL;
    bool recognized = modern_error(o);
    if (t->probing && (q->status == 400 || q->status == 404 || q->status == 405) && !recognized) {
      json_object_put(o); t->legacy_probe = true; la_fail(&x->error, "MCP HTTP discovery requires a legacy handshake"); goto done;
    }
    if (!o || packet(x, o)) { json_object_put(o); fail(x, "MCP HTTP response did not contain a matching JSON-RPC envelope"); goto done; }
    json_object_put(o);
  }
  if (!x->response || q->status < 200 || (q->status >= 300 && q->status < 400)) { fail(x, "MCP HTTP exchange lacks a valid terminal response"); goto done; }
  if (!t->modern && *x->peer->session && q->session_seen && strcmp(q->session, x->peer->session)) { fail(x, "MCP peer changed a live session identifier"); goto done; }
  if (!t->modern && x->initializing && q->status == 200 && q->session_seen && la_mcp_field(x->response, "result")) {
    OPENSSL_cleanse(x->peer->session, sizeof(x->peer->session)); strcpy(x->peer->session, q->session);
  }
  *response = x->response; x->response = NULL; t->phase = LA_MCP_TERMINAL; rc = 0;
done:
  if (x->peer->ordinary == x) x->peer->ordinary = NULL;
  if (started && x->active > x->peer->retired_progress) x->peer->retired_progress = x->active;
  if (rc) {
    if (started && !t->legacy_probe) t->poisoned = true;
    if (!*x->error.text) la_fail(&x->error, "MCP HTTP request failed before a valid response");
    la_fail(e, "%s", x->error.text);
  }
  bool send_cancel = rc && started && !t->modern && !x->initializing && x->active && (t->timed_out || t->cancelled);
  uint64_t cancelled_id = x->active;
  t->busy = false; exchange_free(x);
  /* A poisoned peer cannot poll or reuse its notification connection. Retire
   * that local stream now, preserving the ordinary call's phase/uncertainty;
   * a detached owner may otherwise keep stale credentials connected forever. */
  http_peer *h = t->context;
  if (t->poisoned && h->watch) {
    la_error ignored = {{0}}; (void)stop_http(t, &ignored);
    t->subscription.state = LA_MCP_WATCH_FAILED;
  }
  if (send_cancel) {
    bool timed_out = t->timed_out, cancelled = t->cancelled, poisoned = t->poisoned;
    la_mcp_phase phase = t->phase;
    json_object *notice = json_object_new_object(), *params = json_object_new_object(), *unused = NULL;
    json_object_object_add(notice, "jsonrpc", json_object_new_string("2.0"));
    json_object_object_add(notice, "method", json_object_new_string("notifications/cancelled"));
    json_object_object_add(params, "requestId", json_object_new_uint64(cancelled_id)); json_object_object_add(notice, "params", params);
    la_error ignored = {{0}}; (void)exchange_http(t, notice, 100, NULL, NULL, &unused, &ignored);
    json_object_put(unused); json_object_put(notice);
    t->phase = phase; t->timed_out = timed_out; t->cancelled = cancelled; t->poisoned = poisoned;
  }
  return rc;
}
static int bind_schema(la_mcp_transport *t, const char *name, json_object *schema, la_error *e) {
  return t->modern ? la_mcp_headers_bind(&((http_peer *)t->context)->tools, name, schema, e) : 0;
}
typedef struct { la_tick tick; void *context; } close_progress;
static bool progress_while_closing(void *opaque) {
  close_progress *p = opaque; if (p->tick) (void)p->tick(p->context); return true;
}
static int close_http(la_mcp_transport *t, la_tick tick, void *context, la_mcp_retirement *receipt, la_error *e) {
  http_peer *h = t->context;
  (void)stop_http(t, e);
  if (receipt) *receipt = (la_mcp_retirement){.exit_code = -1, .remote = true};
  if (!h->closing && !t->modern && *h->session && !h->expired) {
    close_progress progress = {tick, context};
    http_exchange *x = exchange_new(t, 1000, progress_while_closing, &progress);
    if (!x || create_transfer(x, &x->primary, NULL, false, true) || add_transfer(x, &x->primary) || drive(x) ||
        x->primary.code != CURLE_OK || !((x->primary.status >= 200 && x->primary.status < 300) || x->primary.status == 404 || x->primary.status == 405)) {
      h->close_failed = true;
    }
    if (x) exchange_free(x);
  }
  h->closing = true;
  if (h->multi && curl_multi_cleanup(h->multi) != CURLM_OK) { la_fail(e, "MCP local HTTP retirement remains pending"); return 1; }
  h->multi = NULL;
  if (h->watch_multi && curl_multi_cleanup(h->watch_multi) != CURLM_OK) { la_fail(e, "MCP notification transport retirement remains pending"); return 1; }
  h->watch_multi = NULL;
  int rc = h->close_failed ? -1 : 0;
  if (rc) la_fail(e, "MCP session termination was not confirmed; local transport is closed");
  la_mcp_headers_free(&h->tools); free(h->url); free(h->ca);
  if (h->token) { OPENSSL_cleanse(h->token, strlen(h->token)); free(h->token); }
  OPENSSL_cleanse(h->session, sizeof(h->session)); free(h); t->context = NULL;
  if (receipt) *receipt = (la_mcp_retirement){.exit_code = -1, .transport_closed = true, .remote = true};
  return rc;
}
static bool loopback(const char *host) {
  if (!strcmp(host, "localhost")) return true;
  unsigned char ip[16];
  if (inet_pton(AF_INET, host, ip) == 1) return ip[0] == 127;
  char value[128]; size_t n = strlen(host);
  if (n >= sizeof(value)) return false;
  strcpy(value, host);
  if (n > 1 && value[0] == '[' && value[n-1] == ']') { memmove(value, value+1, n-2); value[n-2] = 0; }
  struct in6_addr ipv6;
  return inet_pton(AF_INET6, value, &ipv6) == 1 && IN6_IS_ADDR_LOOPBACK(&ipv6);
}
int la_mcp_http_open_token(la_mcp **out, const char *url, const char *token, const char *ca,
                      const la_mcp_options *options, la_tick tick, void *context, la_error *e) {
  if (!out || *out || !url || strlen(url) >= LA_PATH_LIMIT || !options || options->profile < LA_MCP_AUTO || options->profile > LA_MCP_2026 ||
      !options->timeout_ms || options->timeout_ms > 600000 || (ca && (ca[0] != '/' || strlen(ca) >= LA_PATH_LIMIT))) {
    la_fail(e, "Invalid explicit MCP HTTP configuration"); return -1;
  }
  if (curl_global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK) { la_fail(e, "Cannot initialize MCP HTTP transport"); return -1; }
  CURLU *parsed = curl_url(); char *scheme = NULL, *host = NULL, *user = NULL, *password = NULL, *fragment = NULL;
  bool valid = parsed && curl_url_set(parsed, CURLUPART_URL, url, 0) == CURLUE_OK &&
    curl_url_get(parsed, CURLUPART_SCHEME, &scheme, 0) == CURLUE_OK && curl_url_get(parsed, CURLUPART_HOST, &host, 0) == CURLUE_OK;
  if (parsed) { (void)curl_url_get(parsed, CURLUPART_USER, &user, 0); (void)curl_url_get(parsed, CURLUPART_PASSWORD, &password, 0); (void)curl_url_get(parsed, CURLUPART_FRAGMENT, &fragment, 0); }
  bool local = valid && loopback(host);
  valid = valid && !user && !password && !fragment && (!strcmp(scheme, "https") || (!strcmp(scheme, "http") && local));
  curl_free(scheme); curl_free(host); curl_free(user); curl_free(password); curl_free(fragment); if (parsed) curl_url_cleanup(parsed);
  if (!valid) { la_fail(e, "MCP HTTP requires verified HTTPS or loopback HTTP without URL credentials/fragments"); return -1; }
  if (token && (!*token || strlen(token) > 4096 || strspn(token, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~+/=") != strlen(token))) {
    la_fail(e, "MCP bearer credential is missing or invalid"); return -1;
  }
  la_mcp *m = calloc(1, sizeof(*m)); http_peer *h = calloc(1, sizeof(*h));
  if (!m || !h) { free(m); free(h); la_fail(e, "Cannot allocate MCP HTTP client"); return -1; }
  h->url = strdup(url); h->token = token ? strdup(token) : NULL; h->ca = ca ? strdup(ca) : NULL; h->loopback = local;
  h->multi = curl_multi_init(); h->watch_multi = curl_multi_init();
  if (!h->url || (token && !h->token) || (ca && !h->ca) || !h->multi || !h->watch_multi) {
    free(h->url); if (h->token) { OPENSSL_cleanse(h->token, strlen(h->token)); free(h->token); }
    free(h->ca); if (h->multi) curl_multi_cleanup(h->multi); if (h->watch_multi) curl_multi_cleanup(h->watch_multi);
    free(h); free(m); la_fail(e, "Cannot initialize MCP HTTP handles"); return -1;
  }
  m->io = (la_mcp_transport){.context = h, .exchange = exchange_http, .close = close_http, .tool_schema = bind_schema,
    .listen_start = start_http, .listen_stop = stop_http, .poll = poll_http,
    .notification = options->notification, .notification_context = options->notification_context};
  m->timeout = options->timeout_ms; m->profile = options->profile; *out = m;
  return la_mcp_negotiate(m, options->profile, tick, context, e);
}
int la_mcp_http_open(la_mcp **out, const char *url, const char *environment, const char *ca,
                      const la_mcp_options *options, la_tick tick, void *context, la_error *e) {
  const char *token = NULL;
  if (environment && (!*environment || strlen(environment) > 128 ||
      strspn(environment, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_") != strlen(environment) ||
      (*environment >= '0' && *environment <= '9') || !(token = getenv(environment)) || !*token)) {
    la_fail(e, "MCP bearer credential reference is missing or invalid"); return -1;
  }
  return la_mcp_http_open_token(out, url, token, ca, options, tick, context, e);
}
