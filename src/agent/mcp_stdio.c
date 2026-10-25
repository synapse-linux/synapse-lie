/* SPDX-License-Identifier: MIT */
#include "mcp_internal.h"
#include "child.h"
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

typedef struct {
  pid_t pid;
  int fd, log;
  bool eof, exited, term_sent, force_sent, closing, truncated;
  size_t used, log_bytes, received;
  unsigned notices, server_requests;
  uint64_t active, abandoned;
  double progress;
  bool progress_seen;
  int64_t deadline;
  la_tick tick;
  void *tick_context;
  json_object *response;
  char input[LA_MCP_FRAME_LIMIT+1], diagnostics[LA_MCP_LOG_LIMIT+1];
} stdio_peer;

static bool active(la_mcp_transport *t, stdio_peer *s, la_error *e) {
  if (s->tick && !s->tick(s->tick_context)) { t->cancelled = true; la_fail(e, "MCP request cancelled"); return false; }
  if (la_monotonic_ms() >= s->deadline) { t->timed_out = true; la_fail(e, "MCP request deadline exceeded"); return false; }
  return true;
}
static void logs(stdio_peer *s) {
  char b[4096];
  for (unsigned i = 0; i < 16; ++i) {
    ssize_t n = read(s->log, b, sizeof(b));
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) break;
    size_t copy = (size_t)n < LA_MCP_LOG_LIMIT-s->log_bytes ? (size_t)n : LA_MCP_LOG_LIMIT-s->log_bytes;
    memcpy(s->diagnostics+s->log_bytes, b, copy); s->log_bytes += copy; s->diagnostics[s->log_bytes] = 0;
    if (copy < (size_t)n) s->truncated = true;
  }
}
static int observe(stdio_peer *s, la_error *e) {
  if (s->exited) return 0;
  siginfo_t info = {0};
  if (waitid(P_PID, (id_t)s->pid, &info, WEXITED|WNOHANG|WNOWAIT)) {
    if (errno == EINTR) return 0;
    la_fail(e, "Cannot observe owned MCP supervisor"); return -1;
  }
  s->exited = info.si_pid == s->pid; return 0;
}
static int send_bytes(la_mcp_transport *t, const char *p, size_t n, la_error *e) {
  stdio_peer *s = t->context;
  while (n) {
    if (!active(t, s, e)) return -1;
    ssize_t sent = send(s->fd, p, n, MSG_NOSIGNAL);
    if (sent > 0) { p += sent; n -= (size_t)sent; t->phase = LA_MCP_SENT; continue; }
    if (sent < 0 && errno == EINTR) continue;
    if (sent < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      logs(s); struct pollfd fds[] = {{s->fd, POLLOUT, 0}, {s->log, POLLIN, 0}};
      (void)poll(fds, 2, 10); continue;
    }
    la_fail(e, "MCP stdio write failed"); return -1;
  }
  return 0;
}
static int send_json(la_mcp_transport *t, json_object *o, la_error *e) {
  size_t n;
  const char *p = json_object_to_json_string_length(o, JSON_C_TO_STRING_PLAIN, &n);
  if (!p || n >= LA_MCP_FRAME_LIMIT) { la_fail(e, "MCP message exceeds its framing bound"); return -1; }
  return send_bytes(t, p, n, e) || send_bytes(t, "\n", 1, e) ? -1 : 0;
}
static bool id_valid(json_object *id) {
  return json_object_is_type(id, json_type_int) ? json_object_get_int64(id) >= -INT64_C(9007199254740991) &&
    json_object_get_int64(id) <= INT64_C(9007199254740991) : json_object_is_type(id, json_type_string) &&
    json_object_get_string_len(id) <= 128 && strlen(json_object_get_string(id)) == (size_t)json_object_get_string_len(id);
}
static int server_request(la_mcp_transport *t, json_object *frame, const char *method, la_error *e) {
  stdio_peer *s = t->context;
  if (t->modern || ++s->server_requests > 8 || !id_valid(la_mcp_field(frame, "id"))) {
    la_fail(e, "MCP server request violates the selected profile or bound"); return -1;
  }
  json_object *reply = json_object_new_object();
  json_object_object_add(reply, "jsonrpc", json_object_new_string("2.0"));
  json_object_object_add(reply, "id", json_object_get(la_mcp_field(frame, "id")));
  if (!strcmp(method, "ping")) json_object_object_add(reply, "result", json_object_new_object());
  else {
    json_object *error = json_object_new_object();
    json_object_object_add(error, "code", json_object_new_int(-32601));
    json_object_object_add(error, "message", json_object_new_string("Client method is not supported"));
    json_object_object_add(reply, "error", error);
  }
  int rc = send_json(t, reply, e); json_object_put(reply); return rc;
}
static int notification(la_mcp_transport *t, const char *method, json_object *params, la_error *e) {
  stdio_peer *s = t->context;
  if (strncmp(method, "notifications/", 14)) goto invalid;
  if (!strcmp(method, "notifications/progress")) {
    json_object *token = la_mcp_field(params, "progressToken"), *value = la_mcp_field(params, "progress");
    if (s->abandoned && json_object_is_type(token, json_type_int) && json_object_get_uint64(token) == s->abandoned) return 0;
    if (!s->active || s->response || !json_object_is_type(token, json_type_int) || json_object_get_uint64(token) != s->active ||
        (!json_object_is_type(value, json_type_int) && !json_object_is_type(value, json_type_double))) goto invalid;
    double progress = json_object_get_double(value);
    if (!isfinite(progress) || progress < 0 || (s->progress_seen && progress <= s->progress)) goto invalid;
    json_object *total = la_mcp_field(params, "total");
    if (total && ((!json_object_is_type(total, json_type_int) && !json_object_is_type(total, json_type_double)) ||
                  !isfinite(json_object_get_double(total)) || json_object_get_double(total) < 0)) goto invalid;
    s->progress = progress; s->progress_seen = true;
  }
  return t->notification ? t->notification(t->notification_context, method, params, e) : 0;
invalid:
  la_fail(e, "MCP notification has invalid framing, progress correlation or rate"); return -1;
}
static int frame(la_mcp_transport *t, json_object *o, la_error *e) {
  stdio_peer *s = t->context; const char *version = la_string(o, "jsonrpc"), *method = la_string(o, "method");
  json_object *id = la_mcp_field(o, "id"), *params = la_mcp_field(o, "params");
  bool has_id = json_object_object_get_ex(o, "id", &id);
  json_object *method_field = NULL;
  bool has_method = json_object_object_get_ex(o, "method", &method_field);
  if (!json_object_is_type(o, json_type_object) || !version || strcmp(version, "2.0")) goto invalid;
  if (has_method && !has_id && ++s->notices > 256) goto invalid;
  int watched = la_mcp_subscription_packet(t, o, e);
  if (watched) return watched < 0 ? -1 : 0;
  if (t->modern && has_method && !has_id && !s->active) goto invalid;
  if (has_method) {
    if (!method || !*method || strlen(method) > 128 || (params && !json_object_is_type(params, json_type_object)) ||
        la_mcp_field(o, "result") || la_mcp_field(o, "error")) goto invalid;
    return has_id ? server_request(t, o, method, e) : notification(t, method, params, e);
  }
  if (!has_id || !json_object_is_type(id, json_type_int)) goto invalid;
  if (s->abandoned && json_object_get_uint64(id) == s->abandoned) { s->abandoned = 0; return 0; }
  if (json_object_get_uint64(id) != s->active || !s->active || s->response) goto invalid;
  json_object *result = NULL, *error = NULL;
  bool has_result = json_object_object_get_ex(o, "result", &result), has_error = json_object_object_get_ex(o, "error", &error);
  if (has_result == has_error || (has_result && !json_object_is_type(result, json_type_object)) ||
      (has_error && (!json_object_is_type(error, json_type_object) ||
       !json_object_is_type(la_mcp_field(error, "code"), json_type_int) || !la_string(error, "message")))) goto invalid;
  s->response = json_object_get(o); return 0;
invalid:
  la_fail(e, "MCP response is malformed, duplicated or has an unrelated ID"); return -1;
}
static int input(la_mcp_transport *t, la_error *e) {
  stdio_peer *s = t->context;
  for (unsigned chunk = 0; chunk < 16; ++chunk) {
    if (s->used >= LA_MCP_FRAME_LIMIT) { la_fail(e, "MCP stdio frame exceeds its bound"); return -1; }
    ssize_t n = recv(s->fd, s->input+s->used, LA_MCP_FRAME_LIMIT-s->used, 0);
    if (n < 0 && errno == EINTR) continue;
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return 0;
    if (n < 0) { la_fail(e, "MCP stdio read failed"); return -1; }
    if (!n) { s->eof = true; if (s->used) { la_fail(e, "MCP stdout ended inside a frame"); return -1; } return 0; }
    s->used += (size_t)n; s->received += (size_t)n;
    if (s->received > 2u*1024u*1024u) { la_fail(e, "MCP request input exceeds its aggregate bound"); return -1; }
    for (;;) {
      char *end = memchr(s->input, '\n', s->used); if (!end) break;
      size_t consumed = (size_t)(end-s->input)+1, length = consumed-1;
      if (length && s->input[length-1] == '\r') --length;
      json_object *o = length ? la_json(s->input, length, e) : NULL;
      int rc = !o ? -1 : frame(t, o, e); json_object_put(o);
      if (rc) { if (!*e->text) la_fail(e, "MCP stdout must contain JSON-RPC frames only"); return -1; }
      memmove(s->input, s->input+consumed, s->used-consumed); s->used -= consumed;
    }
  }
  return 0;
}
static void cancel(la_mcp_transport *t) {
  stdio_peer *s = t->context; la_error ignored = {{0}};
  json_object *o = json_object_new_object(), *params = json_object_new_object();
  json_object_object_add(o, "jsonrpc", json_object_new_string("2.0"));
  json_object_object_add(o, "method", json_object_new_string("notifications/cancelled"));
  json_object_object_add(params, "requestId", json_object_new_uint64(s->active)); json_object_object_add(o, "params", params);
  la_mcp_phase phase = t->phase; s->tick = NULL; s->deadline = la_monotonic_ms()+20;
  (void)send_json(t, o, &ignored); t->phase = phase; json_object_put(o);
}
static int exchange(la_mcp_transport *t, json_object *request, unsigned timeout,
                       la_tick tick, void *context, json_object **response, la_error *e) {
  stdio_peer *s = t->context; *response = NULL;
  const char *method = la_string(request, "method");
  s->active = json_object_get_uint64(la_mcp_field(request, "id")); s->tick = tick; s->tick_context = context;
  s->deadline = la_monotonic_ms()+timeout; s->notices = s->server_requests = 0; s->received = 0; s->progress_seen = false;
  t->busy = true; t->timed_out = t->cancelled = false; int rc = -1;
  if (send_json(t, request, e)) goto done;
  if (!s->active) { rc = 0; goto done; }
  for (;;) {
    logs(s);
    if (input(t, e)) goto done;
    if (s->response) {
      *response = s->response; s->response = NULL; t->phase = LA_MCP_TERMINAL;
      if (s->eof) t->poisoned = true;
      rc = 0; goto done;
    }
    if (s->eof || observe(s, e) || s->exited) { la_fail(e, "MCP stdio closed before a matching terminal response"); goto done; }
    if (!active(t, s, e)) goto done;
    struct pollfd fds[] = {{s->fd, POLLIN, 0}, {s->log, POLLIN, 0}}; (void)poll(fds, 2, 10);
  }
done:
  if (rc && (t->timed_out || t->cancelled) && t->phase == LA_MCP_SENT && s->active &&
      (t->modern || !method || strcmp(method, "initialize"))) {
    bool timed_out = t->timed_out, cancelled = t->cancelled;
    cancel(t); t->timed_out = timed_out; t->cancelled = cancelled;
  }
  if (rc && t->probing && t->timed_out && !t->cancelled) s->abandoned = s->active;
  else if (rc) t->poisoned = true;
  json_object_put(s->response); s->response = NULL; t->busy = false; s->active = 0;
  s->tick = NULL; s->tick_context = NULL; return rc;
}
static int poll_stdio(la_mcp_transport *t, unsigned wait_ms, la_error *e) {
  stdio_peer *s = t->context;
  s->tick = NULL; s->tick_context = NULL;
  s->notices = s->server_requests = 0; s->received = 0;
  logs(s);
  if (wait_ms) {
    struct pollfd fds[] = {{s->fd, POLLIN, 0}, {s->log, POLLIN, 0}};
    int rc = poll(fds, 2, (int)wait_ms);
    if (rc < 0 && errno != EINTR) { la_fail(e, "Cannot poll MCP stdio notifications"); t->poisoned = true; return -1; }
  }
  s->deadline = la_monotonic_ms()+10;
  if (input(t, e) || observe(s, e) || s->eof || s->exited) {
    if (!*e->text) la_fail(e, "MCP stdio notification channel closed");
    t->poisoned = true;
    if (t->subscription.state == LA_MCP_WATCH_STARTING || t->subscription.state == LA_MCP_WATCH_ACTIVE)
      t->subscription.state = LA_MCP_WATCH_FAILED;
    return -1;
  }
  logs(s); return 0;
}
static int start_stdio(la_mcp_transport *t, json_object *request, unsigned timeout, la_error *e) {
  stdio_peer *s = t->context;
  if (!t->modern) { t->subscription.state = LA_MCP_WATCH_ACTIVE; return 0; }
  s->tick = NULL; s->tick_context = NULL; s->deadline = la_monotonic_ms()+(timeout < 20 ? timeout : 20);
  if (send_json(t, request, e)) { t->poisoned = true; return -1; }
  return 0;
}
static int stop_stdio(la_mcp_transport *t, la_error *e) {
  stdio_peer *s = t->context;
  if (t->modern && t->subscription.id && !s->eof && !s->exited &&
      t->subscription.state != LA_MCP_WATCH_ENDED && t->subscription.state != LA_MCP_WATCH_UNSUPPORTED) {
    json_object *o = json_object_new_object(), *params = json_object_new_object();
    json_object_object_add(o, "jsonrpc", json_object_new_string("2.0"));
    json_object_object_add(o, "method", json_object_new_string("notifications/cancelled"));
    json_object_object_add(params, "requestId", json_object_new_uint64(t->subscription.id));
    json_object_object_add(o, "params", params);
    s->tick = NULL; s->tick_context = NULL; s->deadline = la_monotonic_ms()+20;
    /* Cancellation is best effort; actual process retirement remains close's job. */
    int rc = send_json(t, o, e); json_object_put(o);
    if (rc) { t->poisoned = true; return -1; }
  }
  (void)e; return 0;
}
static const char *diagnostics(const la_mcp_transport *t, size_t *bytes, bool *truncated) {
  const stdio_peer *s = t->context;
  if (bytes) *bytes = s->log_bytes;
  if (truncated) *truncated = s->truncated;
  return s->diagnostics;
}
static int close_stdio(la_mcp_transport *t, la_tick tick, void *context, la_mcp_retirement *receipt, la_error *e) {
  stdio_peer *s = t->context;
  if (receipt) receipt->pid = (int)s->pid;
  if (!s->closing) { (void)shutdown(s->fd, SHUT_WR); s->closing = true; }
  int64_t start = la_monotonic_ms();
  for (;;) {
    logs(s); if (tick) (void)tick(context);
    if (observe(s, e)) return 1;
    if (s->exited) break;
    /* Drain stdout while closing; protocol data cannot delay process reap. */
    char b[4096]; for (unsigned i = 0; i < 16 && recv(s->fd, b, sizeof(b), 0) > 0; ++i) {}
    int64_t elapsed = la_monotonic_ms()-start;
    if (!s->term_sent && elapsed >= 100) { (void)kill(s->pid, SIGTERM); s->term_sent = true; }
    if (!s->force_sent && elapsed >= 400) { (void)kill(s->pid, SIGUSR2); s->force_sent = true; }
    if (elapsed >= 1800) { la_fail(e, "MCP process-tree retirement remains pending"); return 1; }
    struct pollfd fd = {s->log, POLLIN, 0}; (void)poll(&fd, 1, 10);
  }
  int status; pid_t got;
  do { got = waitpid(s->pid, &status, 0); } while (got < 0 && errno == EINTR);
  if (got != s->pid) { la_fail(e, "Cannot reap owned MCP supervisor"); return 1; }
  int code = WIFEXITED(status) ? WEXITSTATUS(status) : WIFSIGNALED(status) ? 128+WTERMSIG(status) : 125;
  bool expected = s->term_sent && !s->force_sent && code == 128+SIGTERM;
  logs(s);
  if (receipt) *receipt = (la_mcp_retirement){.pid = (int)s->pid, .exit_code = code, .exited = true,
    .term_sent = s->term_sent, .force_sent = s->force_sent, .transport_closed = true, .termination_expected = expected};
  close(s->fd); close(s->log); free(s); t->context = NULL;
  if (code && !expected) { la_fail(e, "Owned MCP server exited with status %d", code); return -1; }
  return 0;
}
int la_mcp_stdio_open(la_mcp **out, const char *const argv[], const char *workspace,
                       const la_mcp_options *options, la_tick tick, void *context, la_error *e) {
  if (!out || *out || !argv || !argv[0] || argv[0][0] != '/' || !workspace || workspace[0] != '/' ||
      !options || options->profile < LA_MCP_AUTO || options->profile > LA_MCP_2026 ||
      !options->timeout_ms || options->timeout_ms > 600000) {
    la_fail(e, "Invalid explicit MCP stdio configuration"); return -1;
  }
  int sockets[2] = {-1, -1}, pipes[2] = {-1, -1};
  la_mcp *m = calloc(1, sizeof(*m)); stdio_peer *s = calloc(1, sizeof(*s));
  if (!m || !s) { free(m); free(s); la_fail(e, "Cannot allocate MCP stdio client"); return -1; }
  if (socketpair(AF_UNIX, SOCK_STREAM|SOCK_CLOEXEC, 0, sockets) || pipe2(pipes, O_CLOEXEC) ||
      fcntl(sockets[0], F_SETFL, O_NONBLOCK) || fcntl(pipes[0], F_SETFL, O_NONBLOCK)) goto fail;
  if (la_child_spawn_stdio(argv, workspace, sockets[1], pipes[1], options->guard_fd, &s->pid, e)) goto fail;
  close(sockets[1]); sockets[1] = -1; close(pipes[1]); pipes[1] = -1;
  s->fd = sockets[0]; s->log = pipes[0];
  m->io = (la_mcp_transport){.context = s, .exchange = exchange, .close = close_stdio, .diagnostics = diagnostics,
    .listen_start = start_stdio, .listen_stop = stop_stdio, .poll = poll_stdio,
    .notification = options->notification, .notification_context = options->notification_context};
  m->timeout = options->timeout_ms; m->profile = options->profile; *out = m;
  return la_mcp_negotiate(m, options->profile, tick, context, e);
fail:
  for (size_t i = 0; i < 2; ++i) { if (sockets[i] >= 0) close(sockets[i]); if (pipes[i] >= 0) close(pipes[i]); }
  free(m); free(s); if (!*e->text) la_fail(e, "Cannot create MCP stdio descriptors"); return -1;
}
