/* SPDX-License-Identifier: MIT */
/* Interactive test driver for the raw C MCP component, not a product CLI. */
#include "mcp.h"
#include <assert.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <unistd.h>

typedef struct { la_mcp *peer; int64_t cancel_at; unsigned notifications; bool reenter; } context;
static json_object *field(json_object *o, const char *key) { json_object *v = NULL; json_object_object_get_ex(o, key, &v); return v; }
static bool tick(void *opaque) { return la_monotonic_ms() < ((context *)opaque)->cancel_at; }
static void output(json_object *o) { puts(json_object_to_json_string_ext(o, JSON_C_TO_STRING_PLAIN)); fflush(stdout); json_object_put(o); }
static int notification(void *opaque, const char *method, json_object *params, la_error *error) {
  context *c = opaque; ++c->notifications;
  if (c->reenter) {
    json_object *empty = json_object_new_object(); la_error refused = {{0}};
    assert(!la_mcp_request(c->peer, "test/echo", empty, 100, tick, c, &refused)); json_object_put(empty);
    assert(la_mcp_last_phase(c->peer) == LA_MCP_SENT);
  }
  (void)error; json_object *o = json_object_new_object();
  json_object_object_add(o, "stage", json_object_new_string("notification"));
  json_object_object_add(o, "method", json_object_new_string(method));
  json_object_object_add(o, "params", json_object_get(params)); output(o); return 0;
}
static int close_peer(context *c, la_error *error) {
  la_mcp_retirement r;
  int status = la_mcp_close(&c->peer, NULL, NULL, &r, error);
  json_object *o = json_object_new_object();
  json_object_object_add(o, "stage", json_object_new_string("close"));
  json_object_object_add(o, "status", json_object_new_int(status));
  json_object_object_add(o, "retained", json_object_new_boolean(c->peer != NULL));
  json_object_object_add(o, "pid", json_object_new_int(r.pid));
  json_object_object_add(o, "exit_code", json_object_new_int(r.exit_code));
  json_object_object_add(o, "exited", json_object_new_boolean(r.exited));
  json_object_object_add(o, "term_sent", json_object_new_boolean(r.term_sent));
  json_object_object_add(o, "force_sent", json_object_new_boolean(r.force_sent));
  json_object_object_add(o, "termination_expected", json_object_new_boolean(r.termination_expected));
  json_object_object_add(o, "transport_closed", json_object_new_boolean(r.transport_closed));
  json_object_object_add(o, "remote", json_object_new_boolean(r.remote)); output(o); return status;
}
int main(int argc, char **argv) {
  assert(argc == 6);
  char guard_path[LA_PATH_LIMIT], leak_path[LA_PATH_LIMIT]; la_error error = {{0}};
  assert(!la_join(guard_path, argv[3], "guard.lock", &error)); assert(!la_join(leak_path, argv[3], "leak-forbidden.txt", &error));
  int guard = open(guard_path, O_RDWR|O_CREAT|O_CLOEXEC, 0600), leak = open(leak_path, O_RDWR|O_CREAT, 0600);
  assert(guard >= 0 && leak >= 0 && !flock(guard, LOCK_EX|LOCK_NB));
  context c = {.cancel_at = INT64_MAX};
  const char *server[] = {argv[1], argv[2], argv[4], argv[3], NULL};
  la_mcp_profile profile = !strcmp(argv[5], "2025") ? LA_MCP_2025 : !strcmp(argv[5], "2026") ? LA_MCP_2026 : LA_MCP_AUTO;
  la_mcp_options options = {.profile = profile, .guard_fd = guard, .timeout_ms = !strcmp(argv[4], "legacy-timeout") || !strcmp(argv[4], "legacy-init-hold") ? 150 : 1500,
    .notification = notification, .notification_context = &c};
  int opened = !strcmp(argv[1], "--http") ? la_mcp_http_open(&c.peer, argv[2], strcmp(argv[4], "-") ? argv[4] : NULL,
      getenv("MCP_FIXTURE_CA_FILE"), &options, tick, &c, &error) : la_mcp_stdio_open(&c.peer, server, argv[3], &options, tick, &c, &error);
  json_object *o = json_object_new_object();
  json_object_object_add(o, "stage", json_object_new_string("open"));
  json_object_object_add(o, "status", json_object_new_int(opened));
  json_object_object_add(o, "info", la_mcp_info(c.peer));
  json_object_object_add(o, "error", json_object_new_string(error.text)); output(o);
  char *line = malloc(LA_MCP_FRAME_LIMIT+1); assert(line);
  while (c.peer && fgets(line, LA_MCP_FRAME_LIMIT+1, stdin)) {
    json_object *command = la_json(line, strlen(line), &error); assert(command);
    if (json_object_get_boolean(field(command, "close"))) { json_object_put(command); (void)close_peer(&c, &error); continue; }
    if (field(command, "schema")) {
      error.text[0] = 0;
      int status = la_mcp_tool_schema(c.peer, la_string(command, "name"), field(command, "schema"), &error);
      o = json_object_new_object(); json_object_object_add(o, "stage", json_object_new_string("schema"));
      json_object_object_add(o, "status", json_object_new_int(status)); json_object_object_add(o, "error", json_object_new_string(error.text));
      output(o); json_object_put(command); continue;
    }
    if (json_object_get_boolean(field(command, "diagnostics"))) {
      size_t bytes; bool truncated; (void)la_mcp_diagnostics(c.peer, &bytes, &truncated);
      o = json_object_new_object(); json_object_object_add(o, "stage", json_object_new_string("diagnostics"));
      json_object_object_add(o, "bytes", json_object_new_uint64(bytes)); json_object_object_add(o, "truncated", json_object_new_boolean(truncated));
      output(o); json_object_put(command); continue;
    }
    if (field(command, "listen") || field(command, "poll_ms") || json_object_get_boolean(field(command, "unlisten"))) {
      c.reenter = false;
      error.text[0] = 0; int status;
      if (field(command, "listen")) {
        unsigned timeout = field(command, "timeout_ms") ? (unsigned)json_object_get_int(field(command, "timeout_ms")) : 1000;
        unsigned cancel = (unsigned)json_object_get_int(field(command, "cancel_after_ms"));
        c.cancel_at = cancel ? la_monotonic_ms()+cancel : INT64_MAX;
        status = la_mcp_listen(c.peer, field(command, "listen"), timeout, tick, &c, &error);
      } else if (field(command, "poll_ms")) status = la_mcp_poll(c.peer, (unsigned)json_object_get_int(field(command, "poll_ms")), &error);
      else status = la_mcp_unlisten(c.peer, &error);
      o = json_object_new_object();
      json_object_object_add(o, "stage", json_object_new_string("listen"));
      json_object_object_add(o, "status", json_object_new_int(status));
      json_object_object_add(o, "subscription", la_mcp_listen_info(c.peer));
      json_object_object_add(o, "phase", json_object_new_int((int)la_mcp_last_phase(c.peer)));
      json_object_object_add(o, "ready", json_object_new_boolean(la_mcp_ready(c.peer)));
      json_object_object_add(o, "error", json_object_new_string(error.text)); output(o);
      json_object_put(command); continue;
    }
    const char *method = la_string(command, "method"); json_object *params = field(command, "params");
    if (!params) { params = json_object_new_object(); json_object_object_add(command, "params", params); }
    unsigned timeout = field(command, "timeout_ms") ? (unsigned)json_object_get_int(field(command, "timeout_ms")) : 1500;
    unsigned cancel = (unsigned)json_object_get_int(field(command, "cancel_after_ms"));
    c.cancel_at = cancel ? la_monotonic_ms()+cancel : INT64_MAX; c.reenter = json_object_get_boolean(field(command, "reenter"));
    error.text[0] = 0;
    int64_t received;
    json_object *result = json_object_get_boolean(field(command, "discover")) ?
      la_mcp_discover(c.peer, timeout, &received, tick, &c, &error) :
      la_mcp_request(c.peer, method, params, timeout, tick, &c, &error);
    json_object *remote = la_mcp_remote_error(c.peer);
    o = json_object_new_object(); json_object_object_add(o, "stage", json_object_new_string("reply"));
    json_object_object_add(o, "result", result);
    json_object_object_add(o, "phase", json_object_new_int((int)la_mcp_last_phase(c.peer)));
    json_object_object_add(o, "ready", json_object_new_boolean(la_mcp_ready(c.peer)));
    json_object_object_add(o, "error_code", json_object_get(field(remote, "code")));
    json_object_object_add(o, "error", json_object_new_string(error.text)); output(o);
    json_object_put(remote); json_object_put(command);
  }
  while (c.peer) (void)close_peer(&c, &error);
  free(line); close(guard); close(leak); return 0;
}
