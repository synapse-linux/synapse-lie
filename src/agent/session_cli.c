/* SPDX-License-Identifier: MIT */
#include "session.h"
#include "discovery.h"
#include "mcp_registry.h"
#include <openssl/crypto.h>
#include "control.h"
#include "tmux.h"
#include "backend_host.h"
#include "reconcile.h"
#include "artifact.h"
#include "lifecycle.h"
#include "storage.h"
#include <limits.h>
#include <sys/stat.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static json_object *field(json_object *o, const char *key) {
  json_object *v = NULL; json_object_object_get_ex(o, key, &v); return v;
}
static bool live(json_object *o) { return json_object_get_boolean(field(o, "live_verified")); }
typedef struct { la_tmux *tmux; bool available; } removal_terminal;
static int terminal_remove(void *opaque, const char *id, const char *pane, bool apply, la_error *e) {
  removal_terminal *context = opaque;
  if (!context->available) {
    struct stat st;
    if (context->tmux->socket[0] && lstat(context->tmux->socket, &st) && errno == ENOENT) return 0;
    la_fail(e, "A supported tmux executable is required to verify the retained terminal"); return -1;
  }
  return la_tmux_remove(context->tmux, id, pane, apply, e);
}
static json_object *request(const char *op, const char *id, json_object *status) {
  json_object *o = json_object_new_object();
  json_object_object_add(o, "schema", json_object_new_int(1));
  json_object_object_add(o, "session", json_object_new_string(id));
  json_object_object_add(o, "op", json_object_new_string(op));
  const char *nonce = la_string(status, "nonce");
  if (nonce) json_object_object_add(o, "nonce", json_object_new_string(nonce));
  return o;
}
static int credentials(const char *root, const char *id, json_object *status, la_error *e) {
  if (json_object_get_boolean(field(status, "busy"))) return 0;
  json_object *config = la_session_read(root, id, "config", e);
  const char *variable = la_string(config, "api_key_env");
  if (!variable) { json_object_put(config); la_fail(e, "Missing credential environment reference"); return -1; }
  const char *key = *variable ? getenv(variable) : NULL;
  json_object *req = request("credentials", id, status);
  json_object_object_add(req, "api_key", json_object_new_string(key ? key : ""));
  json_object *mcp = la_mcp_profile_credentials(la_string(config, "mcp_profile"), e);
  if (!mcp) { json_object_put(req); json_object_put(config); return -1; }
  json_object_object_add(req, "mcp_credentials", mcp);
  json_object *reply = la_control_call(root, id, req, 2000, e);
  const char *error = la_string(reply, "error");
  int rc = !reply || (error && strcmp(error, "busy")) ? -1 : 0;
  if (error && rc) la_fail(e, "Cannot initialize session credentials: %s", error);
  size_t private_bytes = 0;
  const char *serialized = json_object_to_json_string_length(req, JSON_C_TO_STRING_PLAIN, &private_bytes);
  if (serialized) OPENSSL_cleanse((char *)serialized, private_bytes);
  json_object *private_values = json_object_get(mcp); la_mcp_credentials_free(&private_values);
  json_object_put(reply); json_object_put(req); json_object_put(config); return rc;
}
static json_object *wait_start(const char *root, const char *id, la_error *e) {
  int64_t deadline = la_monotonic_ms() + 5000;
  while (la_monotonic_ms() < deadline) {
    json_object *state = la_session_status(root, id, e);
    if (state && live(state)) return state;
    json_object_put(state);
    struct timespec delay = {0, 50000000}; nanosleep(&delay, NULL);
  }
  la_fail(e, "Session startup is not yet verified; inspect sessions before retrying"); return NULL;
}
static void printable(char out[81], const char *text) {
  size_t i = 0;
  for (; text && text[i] && i < 80; ++i) {
    unsigned char c = (unsigned char)text[i]; out[i] = c < 32 || c == 127 ? '?' : (char)c;
  }
  out[i] = 0;
}
static void print_row(json_object *row, size_t number, bool jsonl) {
  if (jsonl) { puts(json_object_to_json_string_ext(row, JSON_C_TO_STRING_PLAIN)); return; }
  char name[81]; printable(name, la_string(row, "name"));
  int clients = field(row, "clients") ? json_object_get_int(field(row, "clients")) : -1;
  const char *terminal = clients > 0 ? "attached" : clients == 0 ? "detached" : "unknown";
  printf("%3zu  %.8s  %-20.20s %-18s %s", number, la_string(row, "id"), name, la_string(row, "state"), terminal);
  if (clients > 0) printf(" (%d)", clients);
  if (json_object_get_boolean(field(row, "needs_reconciliation"))) fputs(" [reconciliation required]", stdout);
  putchar('\n');
}
static json_object *resolve(json_object *rows, const char *id, la_error *e) {
  if (!id || strlen(id) < 6 || strlen(id) > 32 || strspn(id, "0123456789abcdef") != strlen(id)) {
    la_fail(e, "Use at least six hexadecimal digits of the session ID"); return NULL;
  }
  json_object *found = NULL;
  for (size_t i = 0; i < json_object_array_length(rows); ++i) {
    json_object *row = json_object_array_get_idx(rows, i);
    if (!strncmp(la_string(row, "id"), id, strlen(id))) {
      if (found) { la_fail(e, "Session prefix is ambiguous"); return NULL; }
      found = row;
    }
  }
  if (!found) la_fail(e, "Session does not belong to this workspace");
  return found ? json_object_get(found) : NULL;
}

int la_session_command(const char *cmd, const char *root, const char *workspace,
                       const la_run_options *options, const la_session_cli_options *cli, la_error *e) {
  la_run_options resolved = *options;
  la_discovery_choice discovery = {0};
  options = &resolved;
  const char *id = cli->id, *name = cli->name;
  bool detach = cli->detach, take_control = cli->take_control;
  sqlite3 *index = NULL; char wid[LA_ID_BYTES], created[LA_ID_BYTES];
  json_object *rows = NULL, *selected = NULL, *status = NULL;
  int result = 1;
  if (la_index_open(root, &index, e) || la_workspace(index, workspace, wid, e)) goto done;
  if (!strcmp(cmd, "storage")) {
    json_object *value = la_storage_view(root, index, wid, cli->quota_update, cli->quota_bytes, cli->adopt, e);
    if (!value) goto done;
    puts(json_object_to_json_string_ext(value, options->jsonl ? JSON_C_TO_STRING_PLAIN : JSON_C_TO_STRING_PRETTY));
    json_object_put(value); result = ferror(stdout) ? 1 : 0; goto done;
  }
  if (!strcmp(cmd, "remove") && la_valid_id(id)) {
    /* Full IDs permit cleanup even when a bounded inventory cannot be listed.
     * The lifecycle implementation still verifies workspace and all leases. */
    rows = json_object_new_array(); selected = json_object_new_object();
    json_object_object_add(selected, "id", json_object_new_string(id));
  } else rows = !strcmp(cmd, "remove") ? la_removal_targets(index, wid, e) : la_sessions(index, wid, e);
  if (!rows) goto done;
  la_tmux tmux; la_error tmux_error = {{0}};
  bool available = la_tmux_init(&tmux, root, &tmux_error) == 0;
  removal_terminal terminal = {&tmux, available};
  la_removal_hooks removal = {.context = &terminal, .terminal = terminal_remove};
  if (!strcmp(cmd, "retention") || !strcmp(cmd, "removals")) {
    json_object *value = NULL;
    if (!strcmp(cmd, "retention")) {
      if (cli->retention_update) {
        json_object *prior = la_retention_policy(root, index, wid, false, 0, 0, e);
        if (!prior) goto done;
        unsigned days = cli->retention_days == UINT_MAX ? (unsigned)json_object_get_int(field(prior, "days")) : cli->retention_days;
        unsigned keep = cli->retention_keep == UINT_MAX ? (unsigned)json_object_get_int(field(prior, "keep")) : cli->retention_keep;
        json_object_put(prior);
        json_object *updated = la_retention_policy(root, index, wid, true, days, keep, e);
        if (!updated) goto done;
        json_object_put(updated);
      }
      value = la_retention(root, index, wid, cli->apply, &removal, e);
    } else {
      json_object *jobs = la_removal_jobs(index, wid, e);
      if (!jobs) goto done;
      value = json_object_new_object(); json_object_object_add(value, "schema", json_object_new_int(1));
      json_object_object_add(value, "workspace", json_object_new_string(wid)); json_object_object_add(value, "jobs", jobs);
    }
    if (!value) goto done;
    puts(json_object_to_json_string_ext(value, options->jsonl ? JSON_C_TO_STRING_PLAIN : JSON_C_TO_STRING_PRETTY));
    json_object_put(value); result = ferror(stdout) ? 1 : 0; goto done;
  }
  if (!strcmp(cmd, "sessions") || !strcmp(cmd, "select")) {
    if (!options->jsonl) {
      json_object *label = json_object_new_string(workspace);
      printf("Workspace: %s\n", json_object_to_json_string_ext(label, JSON_C_TO_STRING_PLAIN)); json_object_put(label);
      puts("  #  ID        Name                 State              Terminal");
    }
    for (size_t i = 0; i < json_object_array_length(rows); ++i) {
      json_object *row = json_object_array_get_idx(rows, i);
      json_object *view = la_session_status(root, la_string(row, "id"), e);
      if (!view) goto done;
      json_object_object_add(row, "state", json_object_get(field(view, "state")));
      json_object_object_add(row, "live_verified", json_object_get(field(view, "live_verified")));
      json_object_object_add(row, "owner_present", json_object_get(field(view, "owner_present")));
      if (field(view, "pid")) json_object_object_add(row, "pid", json_object_get(field(view, "pid")));
      if (field(view, "nonce")) json_object_object_add(row, "nonce", json_object_get(field(view, "nonce")));
      if (field(view, "updated_ms")) json_object_object_add(row, "updated_ms", json_object_get(field(view, "updated_ms")));
      if (field(view, "needs_reconciliation")) json_object_object_add(row, "needs_reconciliation", json_object_get(field(view, "needs_reconciliation")));
      if (field(view, "native")) json_object_object_add(row, "native", json_object_get(field(view, "native")));
      if (field(view, "mcp")) json_object_object_add(row, "mcp", json_object_get(field(view, "mcp")));
      int clients = available ? la_tmux_clients(&tmux, la_string(row, "id")) : -1;
      json_object_object_add(row, "clients", clients < 0 ? NULL : json_object_new_int(clients));
      print_row(row, i+1, options->jsonl); json_object_put(view);
    }
    if (!json_object_array_length(rows) && !options->jsonl) puts("No sessions in this workspace.");
    if (!strcmp(cmd, "sessions") || !isatty(STDIN_FILENO) || options->jsonl) { result = 0; goto done; }
    fputs("Select a session number, [n] New session, or [q] Quit: ", stdout); fflush(stdout);
    char input[128];
    if (!fgets(input, sizeof(input), stdin)) { result = 0; goto done; }
    input[strcspn(input, "\r\n")] = 0;
    if (!strcmp(input, "q") || !*input) { result = 0; goto done; }
    if (!strcmp(input, "n")) cmd = "new";
    else {
      char *end = NULL; unsigned long number = strtoul(input, &end, 10);
      if (!*input || *end || !number || number > json_object_array_length(rows)) { la_fail(e, "Invalid session selection"); goto done; }
      selected = json_object_get(json_object_array_get_idx(rows, number-1));
      cmd = json_object_get_boolean(field(selected, "live_verified")) ? "attach" : "resume";
    }
  }
  if (!strcmp(cmd, "new")) {
    if (!available) { *e = tmux_error; goto done; }
    if (cli->peer) {
      if (la_discovery_choose(cli->peer, cli->discovery_window, cli->probe_timeout,
                               options->model, !!*options->api_key_env, &discovery, e)) goto done;
      resolved.endpoint = discovery.endpoint; resolved.backend_type = "http";
      resolved.discovery = &discovery; resolved.discovery_fresh = true;
    }
    if (la_backend_validate(options, e)) goto done;
    if (!detach && !isatty(STDIN_FILENO)) { la_fail(e, "Use --detach to create a persistent session without a terminal"); goto done; }
    char cwd[LA_PATH_LIMIT];
    if (!getcwd(cwd, sizeof(cwd))) { la_fail(e, "Cannot determine launch directory"); goto done; }
    if (la_session_create(root, index, wid, name ? name : "Session", cwd, created, e)) goto done;
    la_store store;
    if (la_store_open(&store, root, created, e)) goto done;
    int configured = la_session_profile(&store, options, true, e); la_store_close(&store);
    if (configured) goto done;
    selected = la_session_info(index, created, e);
    if (!selected) goto done;
  } else {
    if (cli->peer) {
      la_fail(e, "Peer selection applies only to a new session"); goto done;
    }
    if (options->observe) { la_fail(e, "Observer options apply to new sessions"); goto done; }
    if (!selected) selected = resolve(rows, id, e);
  }
  if (!selected) goto done;
  const char *session = la_string(selected, "id"), *cwd = la_string(selected, "cwd");
  if (!strcmp(cmd, "resume")) {
    json_object *config = la_session_read(root, session, "config", e);
    int mismatch = config ? la_backend_match(la_string(config, "backend"), e) : -1;
    json_object_put(config);
    if (mismatch) goto done;
  }

  if (!strcmp(cmd, "remove")) {
    json_object *value = la_session_remove(root, index, wid, session, &removal, e);
    if (!value) goto done;
    puts(json_object_to_json_string_ext(value, options->jsonl ? JSON_C_TO_STRING_PLAIN : JSON_C_TO_STRING_PRETTY));
    json_object_put(value); result = ferror(stdout) ? 1 : 0; goto done;
  }
  if (!strcmp(cmd, "artifacts") || !strcmp(cmd, "artifact")) {
    la_store view;
    int opened = cli->prune ? la_store_open(&view, root, session, e) : la_store_readonly(&view, root, session, e);
    if (opened) goto done;
    json_object *value = cli->prune ? la_artifact_prune(&view, e) : !strcmp(cmd, "artifact") ?
      la_artifact_inspect(&view, cli->artifact, cli->offset, cli->limit, cli->unregistered, e) :
      la_artifact_inventory(&view, cli->unregistered, e);
    la_store_close(&view);
    if (!value) goto done;
    puts(json_object_to_json_string_ext(value, options->jsonl ? JSON_C_TO_STRING_PLAIN : JSON_C_TO_STRING_PRETTY));
    json_object_put(value); result = ferror(stdout) ? 1 : 0; goto done;
  }
  status = la_session_status(root, session, e);
  if (!status) goto done;
  if (!strcmp(cmd, "observer")) {
    if (!live(status)) { la_fail(e, "Session does not have a verified live owner"); goto done; }
    json_object *req = request("observer", session, status);
    json_object *value = la_control_call(root, session, req, 2000, e);
    json_object_put(req);
    if (!value || la_string(value, "error")) {
      json_object_put(value); la_fail(e, "Observer is disabled or unavailable for this session"); goto done;
    }
    puts(json_object_to_json_string_ext(value, options->jsonl ? JSON_C_TO_STRING_PLAIN : JSON_C_TO_STRING_PRETTY));
    json_object_put(value); result = ferror(stdout) ? 1 : 0; goto done;
  }
  if (!strcmp(cmd, "effects")) {
    json_object *effects = la_session_effects(root, session, cli->operation, e);
    if (!effects) goto done;
    json_object *view = json_object_new_object();
    json_object_object_add(view, "schema", json_object_new_int(1));
    json_object_object_add(view, "session", json_object_new_string(session));
    json_object_object_add(view, "owner_present", json_object_get(field(status, "owner_present")));
    json_object_object_add(view, "effects", effects);
    puts(json_object_to_json_string_ext(view, options->jsonl ? JSON_C_TO_STRING_PLAIN : JSON_C_TO_STRING_PRETTY));
    json_object_put(view); result = ferror(stdout) ? 1 : 0; goto done;
  }
  if (!strcmp(cmd, "reconcile")) {
    json_object *report = la_reconcile_read(cli->report, session, e), *receipt = NULL;
    if (!report) goto done;
    if (live(status)) {
      json_object *req = request("reconcile", session, status);
      json_object_object_add(req, "report", json_object_get(report));
      receipt = la_control_call(root, session, req, 3000, e); json_object_put(req);
      if (!receipt) la_fail(e, "Reconciliation response is unavailable; inspect the operation before retrying because it may have committed");
      else if (la_string(receipt, "error")) {
        la_fail(e, "Reconciliation refused by the current owner: %s", la_string(receipt, "error"));
        json_object_put(receipt); receipt = NULL;
      }
      else if (!json_object_is_type(field(receipt, "schema"), json_type_int) || json_object_get_int(field(receipt, "schema")) != 1 ||
          !la_string(receipt, "session") || strcmp(la_string(receipt, "session"), session) ||
          !la_string(receipt, "operation") || strcmp(la_string(receipt, "operation"), la_string(report, "operation")) ||
          !la_string(receipt, "decision") || strcmp(la_string(receipt, "decision"), la_string(report, "decision")) ||
          !la_string(receipt, "state") || strcmp(la_string(receipt, "state"), "completed") ||
          !json_object_is_type(field(receipt, "sequence"), json_type_int) || json_object_get_int64(field(receipt, "sequence")) <= 0) {
        la_fail(e, "Reconciliation receipt does not match the request; inspect the operation before retrying");
        json_object_put(receipt); receipt = NULL;
      }
    } else if (!field(status, "owner_present") || json_object_get_boolean(field(status, "owner_present"))) {
      la_fail(e, "Cannot reconcile while session ownership is unverified");
    } else {
      la_store store;
      if (!la_store_open(&store, root, session, e)) {
        if (!la_effect_recover(&store, e)) (void)la_effect_reconcile(&store, report, &receipt, e);
        la_store_close(&store);
      }
    }
    json_object_put(report);
    if (!receipt) goto done;
    if (options->jsonl) puts(json_object_to_json_string_ext(receipt, JSON_C_TO_STRING_PLAIN));
    else printf("Operation %s reconciled: %s. No execution was replayed; continue the session explicitly.\n",
      la_string(receipt, "operation"), la_string(receipt, "decision"));
    json_object_put(receipt); result = ferror(stdout) ? 1 : 0; goto done;
  }
  if (!strcmp(cmd, "stop")) {
    if (!live(status)) {
      if (!field(status, "owner_present") || json_object_get_boolean(field(status, "owner_present"))) { la_fail(e, "Session has an unverified owner; no process was stopped"); goto done; }
      result = 0; goto output;
    }
    json_object *req = request("stop", session, status), *reply = la_control_call(root, session, req, 2000, e);
    json_object_put(req);
    if (!reply || la_string(reply, "error")) { json_object_put(reply); la_fail(e, "Stop request was not accepted by the current owner"); goto done; }
    json_object_put(reply);
    int64_t deadline = la_monotonic_ms()+5000;
    while (la_monotonic_ms() < deadline && la_session_owned(root, session, e) == 1) {
      struct timespec delay = {0, 50000000}; nanosleep(&delay, NULL);
    }
    json_object_put(status); status = la_session_status(root, session, e);
    if (!field(status, "owner_present") || json_object_get_boolean(field(status, "owner_present"))) { la_fail(e, "Stop requested; session retirement remains pending"); result = 4; goto output; }
    result = 0; goto output;
  }
  if (!available) { *e = tmux_error; goto done; }
  if (!strcmp(cmd, "new") || !strcmp(cmd, "resume")) {
    if (field(status, "owner_present") && json_object_get_boolean(field(status, "owner_present"))) {
      la_fail(e, "Session already has an owner; attach to it instead of resuming"); goto done;
    }
    json_object *runtime = la_session_read(root, session, "runtime", &tmux_error);
    int guard = la_lifecycle_guard(root, false, e);
    if (guard < 0) { json_object_put(runtime); goto done; }
    if (la_lifecycle_openable(root, session, e)) { close(guard); json_object_put(runtime); goto done; }
    int rc = la_tmux_start(&tmux, root, session, cwd, la_string(runtime, "pane"), e);
    json_object_put(runtime);
    if (rc) { close(guard); goto done; }
    json_object_put(status); status = wait_start(root, session, e);
    if (!status || credentials(root, session, status, e)) { close(guard); goto done; }
    close(guard);
    if (detach) { result = 0; goto output; }
  } else if (!live(status)) { la_fail(e, "Session is not verified live; inspect sessions or use resume"); goto done; }
  else if (credentials(root, session, status, e)) goto done;
  sqlite3_close(index); index = NULL;
  result = la_tmux_attach(&tmux, root, session, cwd, take_control, !strcmp(cmd, "_attach"), e) ? 1 : 0;
  goto done;
output:
  if (status) {
    json_object_object_add(status, "id", json_object_get(field(selected, "id")));
    json_object_object_add(status, "name", json_object_get(field(selected, "name")));
    json_object_object_add(status, "clients", available ? json_object_new_int(la_tmux_clients(&tmux, session)) : NULL);
    if (options->jsonl) puts(json_object_to_json_string_ext(status, JSON_C_TO_STRING_PLAIN));
    else printf("Session %.8s: %s\n", session, la_string(status, "state"));
  }
done:
  sqlite3_close(index); json_object_put(rows); json_object_put(selected); json_object_put(status);
  return result;
}
