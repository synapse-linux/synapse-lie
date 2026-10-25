/* SPDX-License-Identifier: MIT */
#include "runner.h"
#include "child.h"
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#define JSON_ID_MAX UINT64_C(9007199254740991)
struct la_runner {
  pid_t pid;
  int protocol, log;
  bool poisoned, exited, eof, log_truncated, term_sent, kill_sent, cleanup_completed;
  unsigned busy;
  uint64_t next_id, nested_id, callback_call;
  size_t used, log_bytes;
  char input[LA_RUNNER_FRAME_LIMIT + 1], diagnostics[LA_RUNNER_LOG_LIMIT + 1];
  la_error cleanup_error;
  la_runner_phase phase;
};
static json_object *field(json_object *object, const char *key) {
  json_object *value = NULL; json_object_object_get_ex(object, key, &value); return value;
}
static bool exact_keys(json_object *object, const char *const keys[], size_t n) {
  if (!json_object_is_type(object, json_type_object) || json_object_object_length(object) != (int)n) return false;
  for (size_t i = 0; i < n; ++i) { json_object *ignored; if (!json_object_object_get_ex(object, keys[i], &ignored)) return false; }
  return true;
}
static bool integer(json_object *value, uint64_t *out) {
  if (!json_object_is_type(value, json_type_int) || json_object_get_int64(value) <= 0 ||
      json_object_get_uint64(value) > JSON_ID_MAX) return false;
  *out = json_object_get_uint64(value); return true;
}
static int observe(la_runner *r, la_error *e) {
  siginfo_t info = {0};
  if (waitid(P_PID, (id_t)r->pid, &info, WEXITED | WNOHANG | WNOWAIT)) {
    if (errno == EINTR) return 0;
    la_fail(e, "Cannot observe owned runner: %s", strerror(errno)); return -1;
  }
  if (info.si_pid == r->pid) r->exited = true;
  return 0;
}
static void drain_logs(la_runner *r) {
  char bytes[4096];
  for (unsigned i = 0; i < 16; ++i) {
    ssize_t got = read(r->log, bytes, sizeof(bytes));
    if (got < 0 && errno == EINTR) continue;
    if (got <= 0) break;
    size_t keep = (size_t)got < LA_RUNNER_LOG_LIMIT-r->log_bytes ? (size_t)got : LA_RUNNER_LOG_LIMIT-r->log_bytes;
    memcpy(r->diagnostics+r->log_bytes, bytes, keep); r->log_bytes += keep;
    r->diagnostics[r->log_bytes] = 0;
    if (keep != (size_t)got) r->log_truncated = true;
  }
}
static int pump(la_runner *r, short events, int64_t deadline, la_tick tick, void *context, la_error *e) {
  drain_logs(r);
  if (tick && !tick(context)) { la_fail(e, "Runner operation cancelled"); return -1; }
  if (la_monotonic_ms() >= deadline) { la_fail(e, "Runner operation timed out"); return -1; }
  if (observe(r, e)) return -1;
  struct pollfd fds[] = {{r->protocol, events, 0}, {r->log, POLLIN, 0}};
  int result = poll(fds, 2, 10);
  if (result < 0 && errno != EINTR) { la_fail(e, "Runner poll failed: %s", strerror(errno)); return -1; }
  drain_logs(r); return 0;
}
bool la_runner_frame_fits(const char *operation, json_object *parameters, size_t *bytes) {
  if (bytes) *bytes = 0;
  if (!operation || !*operation || !json_object_is_type(parameters, json_type_object)) return false;
  json_object *frame = json_object_new_object();
  json_object_object_add(frame, "protocol", json_object_new_int(1));
  json_object_object_add(frame, "id", json_object_new_uint64(JSON_ID_MAX));
  json_object_object_add(frame, "op", json_object_new_string(operation));
  json_object_object_add(frame, "params", json_object_get(parameters));
  json_object_object_add(frame, "parent_call", json_object_new_uint64(JSON_ID_MAX));
  size_t size = 0;
  const char *encoded = json_object_to_json_string_length(frame, JSON_C_TO_STRING_PLAIN, &size);
  bool fits = encoded && size < LA_RUNNER_FRAME_LIMIT;
  if (bytes) *bytes = size + 1;
  json_object_put(frame); return fits;
}
static int send_frame(la_runner *r, json_object *frame, int64_t deadline, la_tick tick, void *context, la_error *e) {
  size_t bytes;
  const char *encoded = json_object_to_json_string_length(frame, JSON_C_TO_STRING_PLAIN, &bytes);
  if (!encoded || bytes > LA_RUNNER_FRAME_LIMIT-1) { la_fail(e, "Runner frame exceeds its byte limit"); return -1; }
  size_t sent = 0;
  while (sent < bytes+1) {
    if (tick && !tick(context)) { la_fail(e, "Runner operation cancelled"); return -1; }
    if (la_monotonic_ms() >= deadline) { la_fail(e, "Runner operation timed out"); return -1; }
    const char *data = sent < bytes ? encoded+sent : "\n";
    size_t remaining = sent < bytes ? bytes-sent : 1;
    ssize_t n = send(r->protocol, data, remaining, MSG_NOSIGNAL);
    if (n > 0) { sent += (size_t)n; continue; }
    if (n < 0 && errno == EINTR) continue;
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      if (pump(r, POLLOUT, deadline, tick, context, e)) return -1;
      continue;
    }
    la_fail(e, "Runner protocol write failed"); return -1;
  }
  return 0;
}
static json_object *receive_frame(la_runner *r, int64_t deadline, la_tick tick, void *context, la_error *e) {
  for (;;) {
    if (tick && !tick(context)) { la_fail(e, "Runner operation cancelled"); return NULL; }
    if (la_monotonic_ms() >= deadline) { la_fail(e, "Runner operation timed out"); return NULL; }
    char *newline = memchr(r->input, '\n', r->used);
    if (newline) {
      size_t bytes = (size_t)(newline-r->input);
      json_object *frame = la_json(r->input, bytes, e);
      memmove(r->input, newline+1, r->used-bytes-1); r->used -= bytes+1;
      if (!frame || !json_object_is_type(frame, json_type_object)) {
        json_object_put(frame); la_fail(e, "Runner returned an invalid JSON frame"); return NULL;
      }
      return frame;
    }
    if (r->used == LA_RUNNER_FRAME_LIMIT) { la_fail(e, "Runner frame exceeds its byte limit"); return NULL; }
    ssize_t n = read(r->protocol, r->input+r->used, LA_RUNNER_FRAME_LIMIT-r->used);
    if (n > 0) { r->used += (size_t)n; continue; }
    if (!n) { r->eof = true; la_fail(e, "Runner protocol closed before its result"); return NULL; }
    if (errno == EINTR) continue;
    if (errno != EAGAIN && errno != EWOULDBLOCK) { la_fail(e, "Runner protocol read failed"); return NULL; }
    if (pump(r, POLLIN, deadline, tick, context, e)) return NULL;
  }
}
int la_runner_spawn_guarded(la_runner **out, const char *const argv[], const char *cwd, int guard_fd, la_error *e) {
  if (!out || *out || !argv || !argv[0] || argv[0][0] != '/' || !cwd || cwd[0] != '/') {
    la_fail(e, "Runner needs an empty handle and absolute executable/workspace"); return -1;
  }
  struct stat executable;
  if (stat(argv[0], &executable) || !S_ISREG(executable.st_mode) || access(argv[0], X_OK)) {
    la_fail(e, "Cannot spawn runner: executable is missing or not executable"); return -1;
  }
  la_runner *r = calloc(1, sizeof(*r));
  if (!r) { la_fail(e, "Cannot allocate runner"); return -1; }
  r->protocol = r->log = -1;
  int sockets[2] = {-1, -1}, logs[2] = {-1, -1};
  int rc = 0;
  if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sockets) || pipe2(logs, O_CLOEXEC)) { rc = errno; goto fail; }
  /* Move all descriptors above stdio and fd 3 before constructing actions. */
  int *descriptors[] = {&sockets[0], &sockets[1], &logs[0], &logs[1]};
  for (size_t i = 0; i < 4; ++i) {
    if (*descriptors[i] < 4) {
      int fd = fcntl(*descriptors[i], F_DUPFD_CLOEXEC, 4);
      if (fd < 0) { rc = errno; goto fail; }
      close(*descriptors[i]); *descriptors[i] = fd;
    }
  }
  if (la_child_spawn(argv, cwd, sockets[1], logs[1], guard_fd, &r->pid, e)) goto spawn_fail;
  close(sockets[1]); close(logs[1]); r->protocol = sockets[0]; r->log = logs[0];
  *out = r;
  int flags = fcntl(r->protocol, F_GETFL);
  if (flags < 0 || fcntl(r->protocol, F_SETFL, flags | O_NONBLOCK) < 0 ||
      (flags = fcntl(r->log, F_GETFL)) < 0 || fcntl(r->log, F_SETFL, flags | O_NONBLOCK) < 0) {
    la_fail(e, "Cannot configure runner pipes"); r->poisoned = true;
    la_error ignored = {{0}}; (void)la_runner_close(out, NULL, NULL, NULL, &ignored); return -1;
  }
  return 0;
fail:
  la_fail(e, "Cannot spawn runner: %s", strerror(rc));
spawn_fail:
  for (size_t i = 0; i < 2; ++i) { if (sockets[i] >= 0) close(sockets[i]); if (logs[i] >= 0) close(logs[i]); }
  free(r); return -1;
}
int la_runner_spawn(la_runner **out, const char *const argv[], const char *cwd, la_error *e) {
  return la_runner_spawn_guarded(out, argv, cwd, -1, e);
}
json_object *la_runner_call(la_runner *r, const char *operation, json_object *parameters,
                           unsigned timeout_ms, la_tick tick, void *tick_context,
                           la_runner_dispatch dispatch, void *dispatch_context, la_error *e) {
  if (!r || r->poisoned || r->exited || !operation || !*operation || strlen(operation) > 64 ||
      (r->busy && (!r->callback_call || (strcmp(operation, "tool") && strcmp(operation, "hook")))) || r->busy >= 16 ||
      !json_object_is_type(parameters, json_type_object) || !timeout_ms || timeout_ms > 600000 || r->next_id == JSON_ID_MAX) {
    la_fail(e, "Runner admission is unavailable or invalid"); return NULL;
  }
  bool nested = r->busy != 0; ++r->busy;
  la_runner_phase phase = LA_RUNNER_CALL_NOT_SENT; uint64_t id = ++r->next_id;
  int64_t deadline = la_monotonic_ms()+timeout_ms;
  json_object *request = json_object_new_object(), *result = NULL;
  json_object_object_add(request, "protocol", json_object_new_int(1));
  json_object_object_add(request, "id", json_object_new_uint64(id));
  json_object_object_add(request, "op", json_object_new_string(operation));
  json_object_object_add(request, "params", json_object_get(parameters));
  if (nested) json_object_object_add(request, "parent_call", json_object_new_uint64(r->callback_call));
  if (tick && !tick(tick_context)) { la_fail(e, "Runner operation cancelled before dispatch"); goto done; }
  if (send_frame(r, request, deadline, tick, tick_context, e)) goto done;
  phase = LA_RUNNER_CALL_SENT;
  unsigned calls = 0;
  for (;;) {
    json_object *frame = receive_frame(r, deadline, tick, tick_context, e);
    if (!frame) break;
    uint64_t version, actual;
    if (!integer(field(frame, "protocol"), &version) || version != 1) {
      json_object_put(frame); la_fail(e, "Runner protocol version mismatch"); break;
    }
    if (field(frame, "call")) {
      const char *const keys[] = {"protocol", "call", "parent", "tool"};
      const char *const tool_keys[] = {"name", "arguments"};
      json_object *tool = field(frame, "tool"); uint64_t parent;
      const char *name = la_string(tool, "name");
      if (!exact_keys(frame, keys, 4) || !integer(field(frame, "call"), &actual) || actual <= r->nested_id ||
          !integer(field(frame, "parent"), &parent) || parent != id || !exact_keys(tool, tool_keys, 2) || !name ||
          !*name || strlen(name) > 128 || !json_object_is_type(field(tool, "arguments"), json_type_object) ||
          ++calls > LA_RUNNER_NESTED_LIMIT) {
        json_object_put(frame); la_fail(e, "Runner nested call violates its contract"); break;
      }
      r->nested_id = actual;
      la_error nested_error = {{0}};
      uint64_t previous_callback = r->callback_call; r->callback_call = actual;
      json_object *value = dispatch ? dispatch(dispatch_context, actual, name, field(tool, "arguments"), &nested_error) : NULL;
      r->callback_call = previous_callback;
      json_object *reply = json_object_new_object();
      json_object_object_add(reply, "protocol", json_object_new_int(1));
      json_object_object_add(reply, "call", json_object_new_uint64(actual));
      json_object_object_add(reply, "ok", json_object_new_boolean(value != NULL));
      if (value) json_object_object_add(reply, "result", value);
      else json_object_object_add(reply, "error", json_object_new_string(*nested_error.text ? nested_error.text : "Core tool dispatch is unavailable"));
      int sent = send_frame(r, reply, deadline, tick, tick_context, e);
      json_object_put(reply); json_object_put(frame); if (sent) break;
      continue;
    }
    bool ok = json_object_is_type(field(frame, "ok"), json_type_boolean) && json_object_get_boolean(field(frame, "ok"));
    const char *const keys[] = {"protocol", "id", "ok", ok ? "result" : "error"};
    if (!exact_keys(frame, keys, 4) || !integer(field(frame, "id"), &actual) || actual != id ||
        !json_object_is_type(field(frame, "ok"), json_type_boolean)) {
      json_object_put(frame); la_fail(e, "Runner result identity or shape mismatch"); break;
    }
    if (ok && field(frame, "result")) { phase = LA_RUNNER_CALL_TERMINAL; result = json_object_get(field(frame, "result")); }
    else if (!ok && json_object_is_type(field(frame, "error"), json_type_string)) {
      phase = LA_RUNNER_CALL_TERMINAL;
      la_fail(e, "Runner operation failed: %.400s", json_object_to_json_string_ext(field(frame, "error"), JSON_C_TO_STRING_PLAIN));
    }
    else la_fail(e, "Runner result payload is invalid");
    json_object_put(frame); break;
  }
done:
  json_object_put(request); --r->busy; r->phase = phase;
  if (!result) r->poisoned = true;
  return result;
}
const char *la_runner_diagnostics(const la_runner *r, size_t *bytes, bool *truncated) {
  if (bytes) *bytes = r ? r->log_bytes : 0;
  if (truncated) *truncated = r && r->log_truncated;
  return r ? r->diagnostics : "";
}
la_runner_phase la_runner_last_phase(const la_runner *r) { return r ? r->phase : LA_RUNNER_CALL_NOT_SENT; }
bool la_runner_busy(const la_runner *r) { return r && r->busy; }
int la_runner_close(la_runner **handle, la_tick tick, void *context, la_runner_retirement *receipt, la_error *e) {
  if (receipt) *receipt = (la_runner_retirement){.exit_code = -1};
  if (!handle || !*handle) return 0;
  la_runner *r = *handle;
  if (receipt) receipt->pid = (int)r->pid;
  if (r->busy) { la_fail(e, "Runner call has not returned; close is deferred"); return -1; }
  if (!r->poisoned && !r->exited) {
    json_object *empty = json_object_new_object();
    json_object *reply = la_runner_call(r, "shutdown", empty, 500, tick, context, NULL, NULL, &r->cleanup_error);
    const char *const keys[] = {"closed"};
    r->cleanup_completed = reply && exact_keys(reply, keys, 1) && json_object_is_type(field(reply, "closed"), json_type_boolean) && json_object_get_boolean(field(reply, "closed"));
    if (reply && !r->cleanup_completed) la_fail(&r->cleanup_error, "Runner cleanup acknowledgment is invalid");
    json_object_put(reply); json_object_put(empty);
  }
  r->poisoned = true;
  int64_t start = la_monotonic_ms();
  for (;;) {
    drain_logs(r);
    if (tick) (void)tick(context);
    if (observe(r, e)) return -1;
    if (r->exited) break;
    int64_t elapsed = la_monotonic_ms()-start;
    if (!r->term_sent && (!r->cleanup_completed || elapsed >= 100)) { (void)kill(-r->pid, SIGTERM); r->term_sent = true; }
    if (!r->kill_sent && elapsed >= (r->cleanup_completed ? 400 : 300)) { (void)kill(r->pid, SIGUSR2); r->kill_sent = true; }
    if (elapsed >= 1800) { la_fail(e, "Runner retirement is still pending"); return -1; }
    struct pollfd fd = {r->log, POLLIN, 0}; (void)poll(&fd, 1, 10);
  }
  /* WNOWAIT keeps the group leader's identity reserved until final signals. */
  (void)kill(-r->pid, SIGKILL);
  int status;
  while (waitpid(r->pid, &status, 0) < 0) { if (errno != EINTR) { la_fail(e, "Runner reap failed"); return -1; } }
  int exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : WIFSIGNALED(status) ? 128+WTERMSIG(status) : 125;
  if (receipt) *receipt = (la_runner_retirement){.pid = (int)r->pid, .exit_code = exit_code, .exited = true,
    .cleanup_completed = r->cleanup_completed, .term_sent = r->term_sent, .kill_sent = r->kill_sent};
  la_error cleanup_error = r->cleanup_error;
  close(r->protocol); close(r->log); free(r); *handle = NULL;
  if (*cleanup_error.text) { la_fail(e, "%s", cleanup_error.text); return 1; }
  if (exit_code) { la_fail(e, "Runner exited with status %d", exit_code); return 1; }
  return 0;
}
