/* SPDX-License-Identifier: MIT */
#include "http_backend.h"
#include <curl/curl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#define INPUT_CAP (256u * 1024u)
#define EVENT_CAP 8u
#define TOOL_CAP 64u

typedef struct { char *p; size_t n, cap; } buffer;
typedef struct { lie_agent_event_kind kind; json_object *json; } pending_event;
typedef struct { buffer id, name, args; bool present; } tool_parts;
typedef struct {
  CURLM *multi;
  CURL *easy;
  struct curl_slist *headers;
  char *endpoint, *request;
  unsigned char input[INPUT_CAP];
  size_t input_size;
  size_t output_bytes;
  buffer line, frame, text, reasoning;
  tool_parts tools[TOOL_CAP];
  pending_event events[EVENT_CAP];
  size_t head, count;
  uint64_t operation, sequence;
  bool active, paused, loan, transfer_done, done_marker, skip_lf, first_line;
  bool content_type_ok, finish_seen, error;
  bool selected_endpoint;
  unsigned terminal_stage;
  char finish[32], error_message[160];
  json_object *borrowed;
  lie_agent_backend_event held;
} http_backend;

static int append(buffer *b, const char *p, size_t n) {
  if (n > LA_MESSAGE_LIMIT - b->n) return -1;
  size_t need = b->n + n + 1;
  if (need > b->cap) {
    size_t cap = b->cap ? b->cap : 256;
    while (cap < need) cap = cap > (LA_MESSAGE_LIMIT + 1)/2 ? LA_MESSAGE_LIMIT + 1 : cap * 2;
    char *next = realloc(b->p, cap);
    if (!next) return -1;
    b->p = next; b->cap = cap;
  }
  if (n) memcpy(b->p + b->n, p, n);
  b->n += n; b->p[b->n] = 0;
  return 0;
}

static void clear_buffer(buffer *b) { free(b->p); memset(b, 0, sizeof(*b)); }

static void failure(http_backend *h, const char *message) {
  if (h->error) return;
  h->error = true;
  snprintf(h->error_message, sizeof(h->error_message), "%s", message);
}

static int enqueue(http_backend *h, lie_agent_event_kind kind, json_object *owned) {
  if (!owned || h->count == EVENT_CAP) {
    json_object_put(owned); failure(h, "Backend event capacity exceeded"); return -1;
  }
  size_t bytes = 0;
  if (!json_object_to_json_string_length(owned, JSON_C_TO_STRING_PLAIN, &bytes) || bytes > LA_MESSAGE_LIMIT) {
    json_object_put(owned); failure(h, "Backend event exceeds the message limit"); return -1;
  }
  h->events[(h->head + h->count) % EVENT_CAP] = (pending_event){kind, owned};
  ++h->count;
  return 0;
}

static json_object *field(const char *name, const char *value) {
  json_object *o = json_object_new_object();
  if (o) json_object_object_add(o, name, json_object_new_string(value));
  return o;
}

static int add_string(http_backend *h, json_object *o, const char *key, buffer *dest,
                       lie_agent_event_kind kind, bool emit) {
  json_object *value = NULL;
  if (!json_object_object_get_ex(o, key, &value) || !value) return 0;
  const char *s = la_string(o, key);
  if (!s) { failure(h, "Stream contains an invalid string field"); return -1; }
  if (strlen(s) > LA_MESSAGE_LIMIT - h->output_bytes) { failure(h, "Aggregate model output exceeds the message limit"); return -1; }
  if (append(dest, s, strlen(s))) { failure(h, "Model output exceeds the message limit"); return -1; }
  h->output_bytes += strlen(s);
  if (emit && *s) return enqueue(h, kind, field("text", s));
  return 0;
}

static int tool_delta(http_backend *h, json_object *a) {
  if (!json_object_is_type(a, json_type_array) || json_object_array_length(a) > TOOL_CAP) return -1;
  for (size_t i = 0; i < json_object_array_length(a); ++i) {
    json_object *o = json_object_array_get_idx(a, i), *index = NULL, *fn = NULL;
    if (!json_object_is_type(o, json_type_object) || !json_object_object_get_ex(o, "index", &index) ||
        !json_object_is_type(index, json_type_int)) return -1;
    int64_t ix = json_object_get_int64(index);
    if (ix < 0 || ix >= TOOL_CAP) return -1;
    tool_parts *p = &h->tools[ix];
    p->present = true;
    const char *type = la_string(o, "type");
    if (type && strcmp(type, "function")) return -1;
    if (add_string(h, o, "id", &p->id, LIE_AGENT_EVENT_TOOL_DELTA, false)) return -1;
    if (json_object_object_get_ex(o, "function", &fn)) {
      if (!json_object_is_type(fn, json_type_object) ||
          add_string(h, fn, "name", &p->name, LIE_AGENT_EVENT_TOOL_DELTA, false) ||
          add_string(h, fn, "arguments", &p->args, LIE_AGENT_EVENT_TOOL_DELTA, false)) return -1;
    }
    if (p->id.n > 128 || p->name.n > 128) return -1;
  }
  return enqueue(h, LIE_AGENT_EVENT_TOOL_DELTA, json_object_get(a));
}

static int chunk(http_backend *h) {
  if (!h->frame.n) return 0;
  if (h->done_marker) { failure(h, "Data received after the stream terminator"); return -1; }
  size_t bytes = h->frame.n;
  if (bytes && h->frame.p[bytes-1] == '\n') --bytes;
  if (bytes == 6 && !memcmp(h->frame.p, "[DONE]", 6)) { h->done_marker = true; return 0; }
  la_error e = {{0}};
  json_object *o = la_json(h->frame.p, bytes, &e), *choices = NULL, *usage = NULL, *remote_error = NULL;
  if (!o || !json_object_is_type(o, json_type_object)) {
    json_object_put(o); failure(h, "Malformed JSON in model stream"); return -1;
  }
  int rc = -1;
  if (json_object_object_get_ex(o, "error", &remote_error)) {
    failure(h, "Provider reported an error in the model stream"); goto done;
  }
  if (!json_object_object_get_ex(o, "choices", &choices) || !json_object_is_type(choices, json_type_array) ||
      json_object_array_length(choices) > 1) { failure(h, "Expected one model choice"); goto done; }
  if (json_object_array_length(choices)) {
    json_object *choice = json_object_array_get_idx(choices, 0), *delta = NULL, *finish = NULL, *ix = NULL;
    if (!json_object_object_get_ex(choice, "index", &ix) || !json_object_is_type(ix, json_type_int) ||
        json_object_get_int64(ix) != 0 || !json_object_object_get_ex(choice, "delta", &delta) ||
        !json_object_is_type(delta, json_type_object) || h->finish_seen) {
      failure(h, "Invalid or late model choice"); goto done;
    }
    if (add_string(h, delta, "content", &h->text, LIE_AGENT_EVENT_TEXT, true) ||
        add_string(h, delta, "reasoning_content", &h->reasoning, LIE_AGENT_EVENT_REASONING, true)) goto done;
    json_object *calls = NULL;
    if (json_object_object_get_ex(delta, "tool_calls", &calls) && calls && tool_delta(h, calls)) {
      failure(h, "Invalid tool call fragment"); goto done;
    }
    if (json_object_object_get_ex(choice, "finish_reason", &finish) && finish) {
      const char *reason = la_string(choice, "finish_reason");
      if (!reason || (strcmp(reason, "stop") && strcmp(reason, "length") && strcmp(reason, "tool_calls"))) {
        failure(h, "Unsupported model finish reason"); goto done;
      }
      snprintf(h->finish, sizeof(h->finish), "%s", reason); h->finish_seen = true;
    }
  }
  if (json_object_object_get_ex(o, "usage", &usage) && usage &&
      (!json_object_is_type(usage, json_type_object) || enqueue(h, LIE_AGENT_EVENT_USAGE, json_object_get(usage)))) {
    failure(h, "Invalid model usage event"); goto done;
  }
  rc = 0;
done:
  json_object_put(o); return rc;
}

static int line(http_backend *h) {
  char *p = h->line.p;
  size_t n = h->line.n;
  if (h->first_line) {
    h->first_line = false;
    if (n >= 3 && !memcmp(p, "\xef\xbb\xbf", 3)) { p += 3; n -= 3; }
  }
  int rc = 0;
  if (!n) {
    rc = chunk(h);
    h->frame.n = 0;
    if (h->frame.p) h->frame.p[0] = 0;
  } else if (n >= 5 && !memcmp(p, "data:", 5)) {
    p += 5; n -= 5;
    if (n && *p == ' ') { ++p; --n; }
    if (append(&h->frame, p, n) || append(&h->frame, "\n", 1)) {
      failure(h, "SSE frame exceeds the message limit"); rc = -1;
    }
  } else if (n == 4 && !memcmp(p, "data", 4)) {
    if (append(&h->frame, "\n", 1)) { failure(h, "SSE frame exceeds the message limit"); rc = -1; }
  }
  h->line.n = 0;
  if (h->line.p) h->line.p[0] = 0;
  return rc;
}

static void parse_input(http_backend *h) {
  size_t used = 0;
  while (used < h->input_size && !h->count && !h->error) {
    char c = (char)h->input[used++];
    if (c == '\n' && h->skip_lf) { h->skip_lf = false; continue; }
    h->skip_lf = c == '\r';
    if (c == '\r' || c == '\n') line(h);
    else if (append(&h->line, &c, 1)) failure(h, "SSE line exceeds the message limit");
  }
  if (used) {
    memmove(h->input, h->input + used, h->input_size - used);
    h->input_size -= used;
  }
}

static size_t body_callback(char *data, size_t size, size_t count, void *opaque) {
  http_backend *h = opaque;
  if (size && count > SIZE_MAX / size) return 0;
  size_t n = size * count;
  if (!h->content_type_ok) { failure(h, "Expected an HTTP text/event-stream response"); return 0; }
  if (n > INPUT_CAP) { failure(h, "HTTP write chunk exceeds the input limit"); return 0; }
  if (n > INPUT_CAP - h->input_size) { h->paused = true; return CURL_WRITEFUNC_PAUSE; }
  memcpy(h->input + h->input_size, data, n); h->input_size += n;
  return n;
}

static size_t header_callback(char *data, size_t size, size_t count, void *opaque) {
  http_backend *h = opaque;
  if (size && count > SIZE_MAX / size) return 0;
  size_t n = size * count;
  if (n >= 5 && !strncasecmp(data, "HTTP/", 5)) h->content_type_ok = false;
  static const char key[] = "content-type:";
  if (n >= sizeof(key)-1 && !strncasecmp(data, key, sizeof(key)-1)) {
    size_t i = sizeof(key)-1;
    while (i < n && (data[i] == ' ' || data[i] == '\t')) ++i;
    static const char mime[] = "text/event-stream";
    if (n - i >= sizeof(mime)-1 && !strncasecmp(data+i, mime, sizeof(mime)-1)) {
      i += sizeof(mime)-1;
      h->content_type_ok = i == n || data[i] == ';' || data[i] == '\r' || data[i] == '\n' || data[i] == ' ';
    }
  }
  return n;
}

static void cleanup_transfer(http_backend *h) {
  if (h->easy) { curl_multi_remove_handle(h->multi, h->easy); curl_easy_cleanup(h->easy); h->easy = NULL; }
  free(h->request); h->request = NULL;
}

static json_object *assistant(http_backend *h) {
  json_object *message = field("role", "assistant");
  json_object_object_add(message, "content", h->text.n ? json_object_new_string(h->text.p) : NULL);
  if (h->reasoning.n) json_object_object_add(message, "reasoning_content", json_object_new_string(h->reasoning.p));
  json_object *calls = json_object_new_array();
  bool gap = false;
  for (size_t i = 0; i < TOOL_CAP; ++i) {
    tool_parts *p = &h->tools[i];
    if (!p->present) { gap = true; continue; }
    if (gap || !p->id.n || !p->name.n || !p->args.n || strcmp(h->finish, "tool_calls")) goto invalid;
    for (size_t j = 0; j < i; ++j) if (h->tools[j].present && !strcmp(p->id.p, h->tools[j].id.p)) goto invalid;
    la_error e = {{0}};
    json_object *arguments = la_json(p->args.p, p->args.n, &e);
    bool valid = arguments && json_object_is_type(arguments, json_type_object);
    json_object_put(arguments);
    if (!valid) goto invalid;
    json_object *call = field("id", p->id.p), *fn = field("name", p->name.p);
    json_object_object_add(call, "type", json_object_new_string("function"));
    json_object_object_add(fn, "arguments", json_object_new_string(p->args.p));
    json_object_object_add(call, "function", fn); json_object_array_add(calls, call);
  }
  if (!strcmp(h->finish, "tool_calls") && !json_object_array_length(calls)) goto invalid;
  if (json_object_array_length(calls)) json_object_object_add(message, "tool_calls", calls);
  else json_object_put(calls);
  return message;
invalid:
  json_object_put(message); json_object_put(calls);
  failure(h, "Incomplete, repeated or invalid tool calls at the turn boundary"); return NULL;
}

static void finish_transfer(http_backend *h) {
  if (h->count || h->loan) return;
  if (h->terminal_stage == 0) {
    if (!h->error && (!h->finish_seen || !h->done_marker || h->line.n || h->frame.n))
      failure(h, "Model stream ended before a valid terminal boundary");
    cleanup_transfer(h);
    json_object *message = h->error ? NULL : assistant(h);
    if (message) {
      json_object *o = field("finish_reason", h->finish);
      json_object_object_add(o, "message", message);
      enqueue(h, LIE_AGENT_EVENT_TURN, o);
    } else enqueue(h, LIE_AGENT_EVENT_ERROR, field("message", h->error_message));
    h->terminal_stage = 1;
  } else if (h->terminal_stage == 1) {
    json_object *o = field("scope", "local_transport");
    json_object_object_add(o, "remote_retired", NULL);
    enqueue(h, LIE_AGENT_EVENT_RETIRED, o);
    h->terminal_stage = 2; h->active = false;
  }
}

static int capabilities(void *opaque, lie_agent_backend_capabilities *out) {
  (void)opaque;
  if (!out || out->abi_version != LIE_AGENT_BACKEND_ABI || out->struct_size < sizeof(*out)) return -1;
  out->flags = LIE_AGENT_CAP_TEXT | LIE_AGENT_CAP_TOOLS | LIE_AGENT_CAP_REASONING | LIE_AGENT_CAP_USAGE;
  out->max_request_bytes = LA_MESSAGE_LIMIT; out->max_event_bytes = LA_MESSAGE_LIMIT;
  return 0;
}

static void reset(http_backend *h) {
  clear_buffer(&h->line); clear_buffer(&h->frame); clear_buffer(&h->text); clear_buffer(&h->reasoning);
  for (size_t i = 0; i < TOOL_CAP; ++i) {
    clear_buffer(&h->tools[i].id); clear_buffer(&h->tools[i].name); clear_buffer(&h->tools[i].args);
    h->tools[i].present = false;
  }
  h->input_size = h->output_bytes = 0; h->paused = h->transfer_done = h->done_marker = h->skip_lf = false;
  h->content_type_ok = h->finish_seen = h->error = false; h->first_line = true;
  h->terminal_stage = 0; h->finish[0] = h->error_message[0] = 0;
}

static int admit(void *opaque, uint64_t op, const char *json, size_t bytes) {
  http_backend *h = opaque;
  if (h->active || h->loan || h->count) return 1;
  if (!op || op <= h->operation) return -1;
  la_error e = {{0}};
  json_object *request = la_json(json, bytes, &e), *stream = NULL;
  if (!request || !la_string(request, "model") ||
      !json_object_object_get_ex(request, "stream", &stream) || !json_object_is_type(stream, json_type_boolean) ||
      !json_object_get_boolean(stream)) { json_object_put(request); return -1; }
  json_object_put(request);
  reset(h);
  h->easy = curl_easy_init(); h->request = strndup(json, bytes);
  if (!h->easy || !h->request) { cleanup_transfer(h); return -1; }
#define SETOPT(option, value) do { if (curl_easy_setopt(h->easy, option, value) != CURLE_OK) { cleanup_transfer(h); return -1; } } while (0)
  SETOPT(CURLOPT_URL, h->endpoint); SETOPT(CURLOPT_PROTOCOLS_STR, "http,https");
  SETOPT(CURLOPT_FOLLOWLOCATION, 0L); SETOPT(CURLOPT_HTTPHEADER, h->headers);
  if (h->selected_endpoint) {
    SETOPT(CURLOPT_PROXY, ""); SETOPT(CURLOPT_NOPROXY, "*");
    SETOPT(CURLOPT_FRESH_CONNECT, 1L); SETOPT(CURLOPT_FORBID_REUSE, 1L);
    SETOPT(CURLOPT_HTTP_VERSION, CURL_HTTP_VERSION_1_1);
  }
  SETOPT(CURLOPT_POSTFIELDS, h->request); SETOPT(CURLOPT_POSTFIELDSIZE_LARGE, (curl_off_t)bytes);
  SETOPT(CURLOPT_WRITEFUNCTION, body_callback); SETOPT(CURLOPT_WRITEDATA, h);
  SETOPT(CURLOPT_HEADERFUNCTION, header_callback); SETOPT(CURLOPT_HEADERDATA, h);
  SETOPT(CURLOPT_CONNECTTIMEOUT_MS, 15000L); SETOPT(CURLOPT_TIMEOUT_MS, 300000L);
  SETOPT(CURLOPT_NOSIGNAL, 1L); SETOPT(CURLOPT_USERAGENT, "synapse-lie-agent/" LA_VERSION);
#undef SETOPT
  if (curl_multi_add_handle(h->multi, h->easy) != CURLM_OK) { cleanup_transfer(h); return -1; }
  h->operation = op; h->sequence = 0;
  h->active = true;
  return 0;
}

static void perform(http_backend *h) {
  int running = 0;
  if (curl_multi_perform(h->multi, &running) != CURLM_OK) {
    failure(h, "HTTP reactor failure"); return;
  }
  int remaining = 0;
  CURLMsg *msg;
  while ((msg = curl_multi_info_read(h->multi, &remaining))) {
    if (msg->msg != CURLMSG_DONE || msg->easy_handle != h->easy) continue;
    long status = 0;
    curl_easy_getinfo(h->easy, CURLINFO_RESPONSE_CODE, &status);
    if (status != 200) {
      char text[80]; snprintf(text, sizeof(text), "Provider HTTP status %ld", status); failure(h, text);
    } else if (msg->data.result != CURLE_OK) failure(h, "Model transport failed before completion");
    h->transfer_done = true;
  }
}

static int progress(void *opaque, int timeout_ms) {
  http_backend *h = opaque;
  if (timeout_ms < 0 || timeout_ms > 1000) return -1;
  if (h->loan || h->count || !h->active) return 0;
  parse_input(h);
  if (h->count) return 0;
  if (h->error) { h->input_size = 0; finish_transfer(h); return 0; }
  if (h->transfer_done && !h->input_size) { finish_transfer(h); return 0; }
  if (h->paused && INPUT_CAP - h->input_size >= CURL_MAX_WRITE_SIZE) {
    h->paused = false;
    if (curl_easy_pause(h->easy, CURLPAUSE_CONT) != CURLE_OK) failure(h, "Cannot resume model transport");
  }
  perform(h);
  parse_input(h);
  if (h->count) return 0;
  if (!h->error && !h->transfer_done && timeout_ms) {
    int descriptors = 0;
    if (curl_multi_poll(h->multi, NULL, 0, timeout_ms, &descriptors) != CURLM_OK) failure(h, "HTTP poll failed");
    if (!h->error) perform(h);
    parse_input(h);
  }
  if (!h->count && (h->error || (h->transfer_done && !h->input_size))) finish_transfer(h);
  return 0;
}

static int next(void *opaque, lie_agent_backend_event *out) {
  http_backend *h = opaque;
  if (!out || h->loan) return -1;
  if (!h->count) return 0;
  pending_event *p = &h->events[h->head];
  h->borrowed = p->json;
  *out = (lie_agent_backend_event){h->operation, ++h->sequence, p->kind,
    json_object_to_json_string_ext(p->json, JSON_C_TO_STRING_PLAIN), 0};
  out->json_bytes = strlen(out->json);
  h->held = *out; h->loan = true;
  h->head = (h->head + 1) % EVENT_CAP; --h->count;
  return 1;
}

static void release(void *opaque, lie_agent_backend_event *event) {
  http_backend *h = opaque;
  if (!h->loan || !event || event->operation != h->held.operation ||
      event->sequence != h->held.sequence || event->json != h->held.json) return;
  json_object_put(h->borrowed); h->borrowed = NULL; h->loan = false;
  memset(event, 0, sizeof(*event));
}

static int cancel(void *opaque, uint64_t op) {
  http_backend *h = opaque;
  if (!h->active || op != h->operation) return -1;
  failure(h, "Model operation cancelled; remote retirement is unconfirmed");
  return 0;
}

static int close_backend(void *opaque) {
  http_backend *h = opaque;
  if (h->active || h->count || h->loan) return 1;
  cleanup_transfer(h); reset(h);
  curl_multi_cleanup(h->multi); curl_slist_free_all(h->headers); free(h->endpoint); free(h);
  return 0;
}

static int open_backend(lie_agent_backend_ops *out, const char *endpoint, const char *key,
                         bool selected, la_error *e) {
  if (!out || !endpoint || (strncmp(endpoint, "http://", 7) && strncmp(endpoint, "https://", 8)) ||
      strlen(endpoint) > 4096 || strpbrk(endpoint, "\r\n") || (key && strpbrk(key, "\r\n"))) {
    la_fail(e, "Invalid HTTP backend configuration"); return -1;
  }
  if (curl_global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK) { la_fail(e, "Cannot initialize HTTP transport"); return -1; }
  http_backend *h = calloc(1, sizeof(*h));
  if (!h) { la_fail(e, "Cannot allocate HTTP backend"); return -1; }
  h->selected_endpoint = selected;
  h->multi = curl_multi_init(); h->endpoint = strdup(endpoint);
  h->headers = curl_slist_append(NULL, "Content-Type: application/json");
  if (!h->headers) goto fail;
  struct curl_slist *updated = curl_slist_append(h->headers, "Accept: text/event-stream");
  if (!updated) goto fail;
  h->headers = updated;
  if (key && *key) {
    if (strlen(key) > 8192) goto fail;
    char auth[8256]; snprintf(auth, sizeof(auth), "Authorization: Bearer %s", key);
    updated = curl_slist_append(h->headers, auth);
    memset(auth, 0, sizeof(auth));
    if (!updated) goto fail;
    h->headers = updated;
  }
  if (!h->multi || !h->endpoint || !h->headers) goto fail;
  *out = (lie_agent_backend_ops){LIE_AGENT_BACKEND_ABI, sizeof(*out), h,
    capabilities, admit, progress, next, release, cancel, close_backend};
  return 0;
fail:
  close_backend(h); la_fail(e, "Cannot allocate HTTP backend configuration"); return -1;
}
int la_http_backend(lie_agent_backend_ops *out, const char *endpoint, const char *key, la_error *e) {
  return open_backend(out, endpoint, key, false, e);
}
int la_http_backend_selected(lie_agent_backend_ops *out, const char *endpoint, const char *key, la_error *e) {
  return open_backend(out, endpoint, key, true, e);
}
