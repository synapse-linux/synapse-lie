/* SPDX-License-Identifier: MIT */
#include "session.h"
#include "discovery.h"
#include "observer.h"
#include "control.h"
#include "http_backend.h"
#include "backend_host.h"
#include "reconcile.h"
#include "context.h"
#include "artifact.h"
#include "storage.h"
#include "extensions.h"
#include "mcp_registry.h"
#include "mcp_context.h"
#include "codemode.h"
#include <errno.h>
#include <openssl/crypto.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
  la_store *store;
  la_control *control;
  la_observer *observer;
  la_run_options options;
  la_backend_host *host;
  const char *state_root;
  char nonce[LA_ID_BYTES], state[32], api_key[8193];
  int64_t updated;
  bool stop, busy, ready, fatal, reconciliation, retry_retirement;
  json_object *mcp_credentials;
  bool mcp_refresh;
} owner;
static volatile sig_atomic_t stop_signal, cancel_signal;
static void signal_owner(int n) { if (n == SIGINT) cancel_signal = 1; else stop_signal = 1; }

static json_object *field(json_object *o, const char *key) {
  json_object *v = NULL; json_object_object_get_ex(o, key, &v); return v;
}
static json_object *error_reply(const char *error) {
  json_object *o = json_object_new_object();
  json_object_object_add(o, "error", json_object_new_string(error)); return o;
}
static void changed(void *opaque, const char *state) {
  owner *o = opaque;
  snprintf(o->state, sizeof(o->state), "%s", state); o->updated = la_now_ms();
}
static size_t pending_count(owner *, la_error *);
static int owner_state(owner *o, const char *state, la_error *e) {
  if (la_store_state(o->store, state, o->nonce, e)) { o->fatal = o->stop = true; return -1; }
  changed(o, state); return 0;
}
static json_object *handle(void *opaque, json_object *request) {
  owner *o = opaque;
  const char *op = la_string(request, "op"), *id = la_string(request, "session");
  json_object *schema = field(request, "schema");
  if (!schema || !json_object_is_type(schema, json_type_int) || json_object_get_int(schema) != 1 ||
      !op || !id || strcmp(id, o->store->id)) return error_reply("invalid_request");
  json_object_object_foreach(request, key, value) {
    (void)value;
    if (strcmp(key, "schema") && strcmp(key, "op") && strcmp(key, "session") && strcmp(key, "nonce") &&
        (strcmp(op, "credentials") || (strcmp(key, "api_key") && strcmp(key, "mcp_credentials"))) &&
        (strcmp(op, "reconcile") || strcmp(key, "report"))) return error_reply("invalid_request");
  }
  if (strcmp(op, "status")) {
    const char *nonce = la_string(request, "nonce");
    if (!nonce || strcmp(nonce, o->nonce)) return error_reply("stale_incarnation");
  }
  if (!strcmp(op, "observer"))
    return o->observer ? la_observer_info(o->observer) : error_reply("observer_disabled");
  if (!strcmp(op, "reconcile")) {
    if (o->busy || o->stop) return error_reply("busy");
    la_error e = {{0}}; json_object *receipt = NULL;
    if (la_effect_reconcile(o->store, field(request, "report"), &receipt, &e)) return error_reply("reconciliation_refused");
    size_t count = pending_count(o, &e);
    if (!o->fatal) (void)owner_state(o, count ? o->reconciliation ? "waiting_input" : "waiting_approval" : "idle", &e);
    return receipt;
  }
  if (!strcmp(op, "stop")) { if (o->stop) o->retry_retirement = true; o->stop = true; }
  else if (!strcmp(op, "cancel")) cancel_signal = 1;
  else if (!strcmp(op, "credentials")) {
    if (o->busy || o->stop) return error_reply("busy");
    const char *key = la_string(request, "api_key");
    json_object *credentials = field(request, "mcp_credentials");
    if (!key || strlen(key) > 8192 || strpbrk(key, "\r\n") ||
        (credentials && !la_mcp_credentials_valid(credentials)) || (o->options.mcp_profile && !credentials)) return error_reply("invalid_credentials");
    if (*key && o->options.discovery && !o->options.discovery->credential_authorized)
      return error_reply("discovery_credential_not_bound");
    json_object *next = NULL;
    if (credentials && json_object_deep_copy(credentials, &next, NULL)) return error_reply("invalid_credentials");
    if (!json_object_equal(o->mcp_credentials, next)) o->mcp_refresh = true;
    la_mcp_credentials_free(&o->mcp_credentials); o->mcp_credentials = next;
    OPENSSL_cleanse(o->api_key, sizeof(o->api_key)); strcpy(o->api_key, key); o->ready = true;
  } else if (strcmp(op, "status")) return error_reply("unsupported_operation");
  json_object *result = json_object_new_object();
  json_object_object_add(result, "schema", json_object_new_int(1));
  json_object_object_add(result, "session", json_object_new_string(o->store->id));
  json_object_object_add(result, "nonce", json_object_new_string(o->nonce));
  json_object_object_add(result, "pid", json_object_new_int64(getpid()));
  json_object_object_add(result, "state", json_object_new_string(o->stop && strcmp(o->state, "retirement_blocked") ? "stopping" : o->state));
  json_object_object_add(result, "busy", json_object_new_boolean(o->busy || o->stop));
  if (o->options.mcp) json_object_object_add(result, "mcp", la_mcp_registry_status(o->options.mcp));
  if (o->host) json_object_object_add(result, "native", la_host_status(o->host));
  json_object_object_add(result, "needs_reconciliation", json_object_new_boolean(o->reconciliation));
  json_object_object_add(result, "updated_ms", json_object_new_int64(o->updated));
  json_object_object_add(result, "observed_ms", json_object_new_int64(la_now_ms()));
  size_t bytes = 0;
  (void)json_object_to_json_string_length(result, JSON_C_TO_STRING_PLAIN, &bytes);
  if (bytes >= LA_CONTROL_RESPONSE_LIMIT && field(result, "mcp")) {
    /* Preserve owner verification even when native diagnostics consume most
     * of the control response budget. Full MCP reports use the journal path. */
    json_object *mcp = field(result, "mcp"); json_object_object_del(mcp, "peers");
    json_object_object_add(mcp, "peers_omitted", json_object_new_boolean(true));
    (void)json_object_to_json_string_length(result, JSON_C_TO_STRING_PLAIN, &bytes);
    if (bytes >= LA_CONTROL_RESPONSE_LIMIT) {
      json_object_object_del(result, "mcp"); json_object_object_add(result, "mcp_status_omitted", json_object_new_boolean(true));
    }
  }
  return result;
}
static bool owner_tick(void *opaque) {
  owner *o = opaque; la_control_poll(o->control);
  la_observer_poll(o->observer);
  la_error ignored = {{0}}; (void)la_mcp_registry_poll(o->options.mcp, &ignored);
  return !o->stop && !stop_signal && !cancel_signal;
}
static bool retirement_tick(void *opaque) {
  owner *o = opaque;
  if (o->control) la_control_poll(o->control);
  la_observer_poll(o->observer);
  return true;
}

json_object *la_session_status(const char *root, const char *id, la_error *e) {
  json_object *snapshot = la_session_read(root, id, "snapshot", e);
  int owned = la_session_owned(root, id, e);
  json_object *request = json_object_new_object();
  json_object_object_add(request, "schema", json_object_new_int(1));
  json_object_object_add(request, "session", json_object_new_string(id));
  json_object_object_add(request, "op", json_object_new_string("status"));
  json_object *reply = owned == 1 ? la_control_call(root, id, request, 200, e) : NULL;
  json_object_put(request);
  const char *nonce = la_string(reply, "nonce"), *saved = la_string(snapshot, "nonce"), *reply_id = la_string(reply, "session");
  bool verified = owned == 1 && reply_id && !strcmp(reply_id, id) && nonce && saved &&
    la_valid_id(nonce) && !strcmp(nonce, saved) && la_string(reply, "state");
  if (!verified) {
    json_object_put(reply); reply = json_object_new_object();
    const char *previous = la_string(snapshot, "state");
    const char *state = owned == 0 ? previous && (!strcmp(previous, "stopped") || !strcmp(previous, "failed")) ? previous : "failed" : "unknown";
    json_object_object_add(reply, "state", json_object_new_string(state));
    json_object_object_add(reply, "session", json_object_new_string(id));
    json_object_object_add(reply, "schema", json_object_new_int(1));
    json_object_object_add(reply, "observed_ms", json_object_new_int64(la_now_ms()));
    if (snapshot && field(snapshot, "updated_ms")) json_object_object_add(reply, "updated_ms", json_object_get(field(snapshot, "updated_ms")));
    if (owned == 0) {
      la_error ignored = {{0}}; json_object *effects = la_session_effects(root, id, NULL, &ignored);
      bool uncertain = false;
      for (size_t i = 0; effects && i < json_object_array_length(effects); ++i) {
        const char *state = la_string(json_object_array_get_idx(effects, i), "state");
        if (!state || strcmp(state, "prepared")) uncertain = true;
      }
      json_object_object_add(reply, "needs_reconciliation", effects ? json_object_new_boolean(uncertain) : NULL);
      json_object_put(effects);
    }
  }
  json_object_object_add(reply, "live_verified", json_object_new_boolean(verified));
  json_object_object_add(reply, "owner_present", owned >= 0 ? json_object_new_boolean(owned == 1) : NULL);
  json_object_put(snapshot); return reply;
}

int la_session_profile(la_store *store, const la_run_options *options, bool seed, la_error *e) {
  if (options->observer_port > 65535 || (!options->observe && options->observer_port)) {
    la_fail(e, "Invalid observer options"); return -1;
  }
  if (options->discovery_fresh && !options->discovery) {
    la_fail(e, "Missing fresh discovery selection"); return -1;
  }
  if (!options->api_key_env || la_backend_validate(options, e)) return -1;
  json_object *config = json_object_new_object();
  json_object_object_add(config, "schema", json_object_new_int(1));
  json_object_object_add(config, "workspace", json_object_new_string(options->workspace));
  json_object_object_add(config, "instruction_cwd", json_object_new_string(options->instruction_cwd ? options->instruction_cwd : options->workspace));
  json_object_object_add(config, "context_tokens", json_object_new_int64(la_context_limit(options)));
  json_object_object_add(config, "max_total_tokens", json_object_new_uint64(la_context_run_budget(options)));
  json_object_object_add(config, "auto_compact", json_object_new_boolean(options->auto_compact));
  if (options->plugins_profile) json_object_object_add(config, "plugins_profile", json_object_new_string(options->plugins_profile));
  if (options->mcp_profile) json_object_object_add(config, "mcp_profile", json_object_new_string(options->mcp_profile));
  if (options->codemode_profile) json_object_object_add(config, "codemode_profile", json_object_new_string(options->codemode_profile));
  if (seed && options->mcp_context_file) {
    json_object *selection = la_mcp_context_read(options->mcp_context_file, e);
    if (!selection) { json_object_put(config); return -1; }
    json_object_object_add(config, "initial_mcp_context", selection);
  }
  json_object_object_add(config, "endpoint", options->endpoint ? json_object_new_string(options->endpoint) : NULL);
  json_object_object_add(config, "backend", json_object_new_string(la_backend_is_native(options) ? "native" : "http"));
  if (la_backend_is_native(options)) {
    json_object_object_add(config, "model_path", json_object_new_string(options->model_path));
    json_object_object_add(config, "prefill_chunk", json_object_new_int64(options->prefill_chunk));
  }
  json_object_object_add(config, "model", json_object_new_string(options->model));
  json_object_object_add(config, "api_key_env", json_object_new_string(options->api_key_env));
  json_object_object_add(config, "observer_enabled", json_object_new_boolean(options->observe));
  json_object_object_add(config, "observer_port", json_object_new_int64(options->observer_port));
  json_object *discovery = options->discovery ? la_discovery_choice_json(options->discovery) : NULL;
  if (options->discovery && !discovery) {
    json_object_put(config); la_fail(e, "Invalid discovery selection"); return -1;
  }
  if (discovery) json_object_object_add(config, "discovery", discovery);
  json_object_object_add(config, "max_turns", json_object_new_int((int)options->max_turns));
  json_object_object_add(config, "max_tokens", json_object_new_int((int)options->max_tokens));
  json_object_object_add(config, "autostart", json_object_new_boolean(seed && options->prompt));
  json_object_object_add(config, "initial_allow_write", json_object_new_boolean(seed && options->allow_write));
  json_object_object_add(config, "initial_allow_command", json_object_new_boolean(seed && options->allow_command));
  int rc = sqlite3_exec(store->db, "BEGIN IMMEDIATE", NULL, NULL, NULL) == SQLITE_OK ? 0 : -1;
  if (!rc) rc = la_store_metadata_set(store, "config", config, e);
  if (!rc && options->discovery_fresh)
    rc = la_store_event(store, "discovery.selected", NULL, discovery, e);
  if (!rc && seed && options->prompt) {
    json_object *message = json_object_new_object();
    json_object_object_add(message, "role", json_object_new_string("user"));
    json_object_object_add(message, "content", json_object_new_string(options->prompt));
    rc = la_store_event(store, "message", NULL, message, e); json_object_put(message);
  }
  if (!rc && sqlite3_exec(store->db, "COMMIT", NULL, NULL, NULL) != SQLITE_OK) rc = -1;
  if (rc) { sqlite3_exec(store->db, "ROLLBACK", NULL, NULL, NULL); if (!e->text[0]) la_fail(e, "Cannot persist session profile"); }
  json_object_put(config); return rc;
}

static void show_pending(owner *o) {
  la_error ignored = {{0}};
  json_object *pending = la_effect_pending(o->store, &ignored);
  if (pending && json_object_array_length(pending)) {
    puts("Pending tool calls:");
    /* JSON presentation quotes control bytes, including terminal escapes. */
    puts(json_object_to_json_string_ext(pending, JSON_C_TO_STRING_PRETTY));
    puts("Use /approve write, /approve command, or /continue. Inspect with /effects; uncertain effects require /reconcile REPORT_PATH.");
  }
  json_object_put(pending);
}

static size_t pending_count(owner *o, la_error *e) {
  json_object *pending = la_effect_pending(o->store, e);
  if (!pending) { o->fatal = o->stop = true; return 0; }
  size_t count = json_object_array_length(pending);
  o->reconciliation = false;
  for (size_t i = 0; i < count; ++i) {
    const char *state = la_string(json_object_array_get_idx(pending, i), "state");
    if (!state || strcmp(state, "prepared")) o->reconciliation = true;
  }
  json_object_put(pending); return count;
}

static int run_owner(owner *o, const char *prompt, la_error *e) {
  if (!prompt && !strcmp(o->state, "waiting_storage")) {
    o->busy = true;
    int ready = la_storage_retry_ready(o->store, owner_tick, o, e);
    o->busy = false;
    if (ready) {
      fprintf(stderr, "Storage is still unavailable: %s\n", e->text);
      return 3;
    }
  }
  o->busy = true;
  if (o->options.extensions && !la_extensions_ready(o->options.extensions)) {
    int retired = la_extensions_close(&o->options.extensions, retirement_tick, o, e);
    if (retired) fprintf(stderr, "Extension retirement: %s\n", e->text);
    if (o->options.extensions) { o->fatal = o->stop = true; return 1; }
  }
  if (!o->options.extensions && la_extensions_open(&o->options.extensions, o->options.plugins_profile,
      o->options.workspace, o->store->lock_fd, owner_tick, o, e)) {
    fprintf(stderr, "Plugin pipeline not started: %s\n", e->text);
    o->fatal = o->stop = true; return 1;
  }
  if (o->options.mcp && (o->mcp_refresh || !la_mcp_registry_alive(o->options.mcp))) {
    int retired = la_mcp_registry_close(&o->options.mcp, o->store, retirement_tick, o, e);
    if (retired) fprintf(stderr, "MCP retirement: %s\n", e->text);
    if (o->options.mcp) { o->fatal = o->stop = true; return 1; }
  }
  if (!o->options.mcp && la_mcp_registry_open(&o->options.mcp, o->options.mcp_profile,
      o->options.workspace, o->store->lock_fd, o->mcp_credentials, owner_tick, o, e)) {
    fprintf(stderr, "MCP registry not started: %s\n", e->text);
    o->fatal = o->stop = true; return 1;
  }
  o->mcp_refresh = false;
  if (o->options.codemode && !la_codemode_ready(o->options.codemode)) {
    int retired = la_codemode_close(&o->options.codemode,o->store,retirement_tick,o,e);
    if (retired) fprintf(stderr,"Codemode retirement: %s\n",e->text);
    if (o->options.codemode) { o->fatal = o->stop = true; return 1; }
  }
  if (!o->options.codemode && la_codemode_open(&o->options.codemode,o->options.codemode_profile,
      o->options.workspace,o->store->lock_fd,owner_tick,o,e)) {
    fprintf(stderr,"Codemode owner not started: %s\n",e->text);
    o->fatal = o->stop = true; return 1;
  }
  o->busy = false;
  if (la_backend_is_native(&o->options) && !o->host &&
      la_host_open(&o->host, o->state_root, &o->options, e)) {
    fprintf(stderr, "Native run not started: %s\n", e->text);
    if (o->host) o->fatal = o->stop = true;
    return 1;
  }
  cancel_signal = 0; o->busy = true; o->options.prompt = prompt;
  int rc = la_run(o->store, &o->options, e);
  o->busy = false; cancel_signal = 0; o->options.prompt = NULL;
  if (rc) fprintf(stderr, "%s\n", e->text);
  if (rc != 3) o->options.allow_command = o->options.allow_write = false;
  size_t count = pending_count(o, e);
  bool waiting_context = rc == 3 && !strcmp(o->state, "waiting_context");
  bool waiting_storage = rc == 3 && !strcmp(o->state, "waiting_storage");
  if (!o->stop && !stop_signal && owner_state(o, waiting_storage ? "waiting_storage" : count ? o->reconciliation ? "waiting_input" : "waiting_approval" : waiting_context ? "waiting_context" : "idle", e)) return -1;
  if (rc == 3) show_pending(o);
  return rc;
}

int la_session_serve(const char *root, const char *id, la_error *e) {
  const char *pane = getenv("TMUX_PANE");
  if (!pane || pane[0] != '%' || !pane[1] || strspn(pane+1, "0123456789") != strlen(pane+1)) {
    la_fail(e, "The persistent session owner must run in its managed tmux pane"); return 1;
  }
  la_store store;
  if (la_store_open(&store, root, id, e)) return 1;
  json_object *config = la_store_metadata_get(&store, "config", e);
  owner o = {.store = &store, .state_root = root};
  la_discovery_choice discovery = {0};
  char *input = NULL;
  int result = 1;
  if (!config || la_id(o.nonce, e)) goto done;
  o.options = (la_run_options){.workspace = la_string(config, "workspace"), .endpoint = la_string(config, "endpoint"),
    .plugins_profile = la_string(config, "plugins_profile"),
    .mcp_profile = la_string(config, "mcp_profile"),
    .codemode_profile = la_string(config, "codemode_profile"),
    .model = la_string(config, "model"), .api_key_env = la_string(config, "api_key_env"),
    .backend_type = la_string(config, "backend"), .model_path = la_string(config, "model_path"),
    .context_tokens = (unsigned)json_object_get_int64(field(config, "context_tokens")),
    .instruction_cwd = la_string(config, "instruction_cwd"),
    .max_total_tokens = json_object_get_uint64(field(config, "max_total_tokens")),
    .auto_compact = json_object_get_boolean(field(config, "auto_compact")),
    .prefill_chunk = (unsigned)json_object_get_int64(field(config, "prefill_chunk")),
    .api_key = o.api_key, .owner_nonce = o.nonce, .tick = owner_tick, .tick_context = &o, .state_changed = changed,
    .max_turns = (unsigned)json_object_get_int(field(config, "max_turns")),
    .max_tokens = (unsigned)json_object_get_int(field(config, "max_tokens"))};
  json_object *selection = NULL;
  if (json_object_object_get_ex(config, "discovery", &selection)) {
    if (la_discovery_choice_load(selection, &discovery, e)) goto done;
    o.options.discovery = &discovery;
  }
  if (la_observer_options(config, &o.options.observe, &o.options.observer_port, e)) goto done;
  if (!o.options.workspace || !o.options.api_key_env || la_backend_validate(&o.options, e)) {
    la_fail(e, "Invalid persisted session profile"); goto done;
  }
  stop_signal = cancel_signal = 0;
  struct sigaction action = {.sa_handler = signal_owner}; sigemptyset(&action.sa_mask);
  sigaction(SIGINT, &action, NULL); sigaction(SIGTERM, &action, NULL); sigaction(SIGHUP, &action, NULL);
  signal(SIGPIPE, SIG_IGN);
  json_object *runtime = json_object_new_object();
  json_object_object_add(runtime, "pane", json_object_new_string(pane));
  json_object_object_add(runtime, "pid", json_object_new_int64(getpid()));
  if (la_store_metadata_set(&store, "runtime", runtime, e)) { json_object_put(runtime); goto done; }
  json_object_put(runtime);
  if (la_effect_recover(&store, e) || owner_state(&o, "starting", e)) goto done;
  o.control = la_control_open(root, id, handle, &o, e);
  if (o.options.observe && o.control) {
    o.observer = la_observer_open(&store, o.nonce, o.options.observer_port, e);
    if (!o.observer) goto done;
  }
  size_t count = pending_count(&o, e);
  if (!o.control || o.fatal) goto done;
  bool artifact_problem = la_artifact_verify_all(&store, owner_tick, &o, e) != 0;
  if (artifact_problem) fprintf(stderr, "Artifact recovery blocked: %s\n", e->text);
  if (owner_state(&o, artifact_problem ? "waiting_storage" : count ? o.reconciliation ? "waiting_input" : "waiting_approval" : "idle", e)) goto done;
  input = malloc(256u * 1024u + 1);
  if (!input) { la_fail(e, "Cannot allocate session input"); goto done; }
  printf("lie-agent %s\nSession: %s\n", LA_VERSION, id);
  puts("Detach: Ctrl-b d. Commands: /continue, /approve write, /approve command, /effects [OPERATION], /reconcile REPORT_PATH, /exit.");
  puts("Use /compact to summarize older history without executing tools.");
  show_pending(&o);
  bool automatic = json_object_get_boolean(field(config, "autostart"));
  size_t used = 0; bool prompt_visible = false, discarding = false;
  while (!o.stop && !stop_signal) {
    la_control_poll(o.control);
    la_observer_poll(o.observer);
    la_error observed = {{0}}; (void)la_mcp_registry_poll(o.options.mcp, &observed);
    if (automatic && o.ready) {
      o.options.allow_write = json_object_get_boolean(field(config, "initial_allow_write"));
      o.options.allow_command = json_object_get_boolean(field(config, "initial_allow_command"));
      json_object_object_add(config, "autostart", json_object_new_boolean(false));
      json_object_object_del(config, "initial_allow_write"); json_object_object_del(config, "initial_allow_command");
      o.options.mcp_context_selection = json_object_get(field(config, "initial_mcp_context"));
      json_object_object_del(config, "initial_mcp_context");
      if (la_store_metadata_set(&store, "config", config, e)) { json_object_put(o.options.mcp_context_selection); o.options.mcp_context_selection = NULL; goto done; }
      automatic = false; run_owner(&o, NULL, e); prompt_visible = false;
      json_object_put(o.options.mcp_context_selection); o.options.mcp_context_selection = NULL;
      continue;
    }
    if (!prompt_visible) { fputs("lie-agent> ", stdout); fflush(stdout); prompt_visible = true; }
    if (cancel_signal) { cancel_signal = 0; used = 0; prompt_visible = false; fputc('\n', stdout); }
    struct pollfd p = {STDIN_FILENO, POLLIN, 0};
    int rc = poll(&p, 1, 50);
    if (rc < 0) { if (errno == EINTR) continue; la_fail(e, "Cannot poll session input"); goto done; }
    if (!rc) continue;
    ssize_t n = read(STDIN_FILENO, input+used, 256u*1024u-used);
    if (n <= 0) { if (n < 0 && errno == EINTR) continue; break; }
    used += (size_t)n; input[used] = 0;
    if (discarding) {
      char *end = memchr(input, '\n', used);
      if (!end) { used = 0; continue; }
      size_t skipped = (size_t)(end-input)+1;
      memmove(input, input+skipped, used-skipped); used -= skipped; input[used] = 0; discarding = false;
    }
    char *line_end;
    while ((line_end = memchr(input, '\n', used))) {
      size_t length = (size_t)(line_end-input), consumed = length+1;
      input[length] = 0;
      if (length && input[length-1] == '\r') input[--length] = 0;
      if (!strcmp(input, "/exit")) o.stop = true;
      else if (!strcmp(input, "/effects") || !strncmp(input, "/effects ", 9)) {
        json_object *effects = la_effect_inspect(&store, input[8] ? input+9 : NULL, e);
        if (effects) { puts(json_object_to_json_string_ext(effects, JSON_C_TO_STRING_PRETTY)); json_object_put(effects); }
        else fprintf(stderr, "%s\n", e->text);
      }
      else if (!strncmp(input, "/reconcile ", 11)) {
        json_object *report = la_reconcile_read(input+11, id, e), *receipt = NULL;
        if (!report || la_effect_reconcile(&store, report, &receipt, e)) fprintf(stderr, "%s\n", e->text);
        else {
          puts(json_object_to_json_string_ext(receipt, JSON_C_TO_STRING_PRETTY));
          size_t remaining = pending_count(&o, e);
          if (!o.fatal) (void)owner_state(&o, remaining ? o.reconciliation ? "waiting_input" : "waiting_approval" : "idle", e);
          puts("Resolution recorded without replay. Use /continue explicitly.");
        }
        json_object_put(report); json_object_put(receipt);
      }
      else if (!strcmp(input, "/approve write") || !strcmp(input, "/approve command")) {
        size_t pending = pending_count(&o, e);
        if (!pending) puts("No pending tool call to approve.");
        else if (o.reconciliation) puts("Reconcile the uncertain outcome before approving further tool calls.");
        else {
          if (!strcmp(input, "/approve write")) o.options.allow_write = true;
          else o.options.allow_command = true;
          run_owner(&o, NULL, e);
        }
      }
      else if (!strcmp(input, "/compact")) {
        if (!o.ready) puts("Attach with lie-agent first to initialize this session's credentials.");
        else {
          o.options.compact_only = true;
          run_owner(&o, NULL, e);
          o.options.compact_only = false;
        }
      }
      else if (!strcmp(input, "/continue")) run_owner(&o, NULL, e);
      else if (!strcmp(input, "/mcp-catalog") || !strncmp(input, "/mcp-context ", 13)) {
        if (!o.ready) puts("Attach with lie-agent first to initialize this session's credentials.");
        else if (pending_count(&o, e)) puts("Settle pending tools before selecting MCP context.");
        else {
          o.busy = true;
          if (o.options.mcp && (o.mcp_refresh || !la_mcp_registry_alive(o.options.mcp))) {
            int retired = la_mcp_registry_close(&o.options.mcp, &store, retirement_tick, &o, e);
            if (retired) fprintf(stderr, "MCP retirement: %s\n", e->text);
          }
          if (!o.options.mcp) (void)la_mcp_registry_open(&o.options.mcp, o.options.mcp_profile, o.options.workspace,
            store.lock_fd, o.mcp_credentials, owner_tick, &o, e);
          if (!o.options.mcp || la_mcp_registry_refresh(o.options.mcp, true, owner_tick, &o, e) ||
              !la_mcp_registry_ready(o.options.mcp)) fprintf(stderr, "MCP catalog unavailable: %s\n", e->text);
          else if (!strcmp(input, "/mcp-catalog")) {
            json_object *catalog = la_mcp_registry_data_catalog(o.options.mcp, e);
            if (catalog) puts(json_object_to_json_string_ext(catalog, JSON_C_TO_STRING_PRETTY));
            else fprintf(stderr, "%s\n", e->text);
            json_object_put(catalog); o.mcp_refresh = false;
          } else {
            json_object *selection = la_mcp_context_read(input+13, e);
            if (!selection || la_mcp_context_import(&store, o.options.mcp, selection, owner_tick, &o, false, e)) fprintf(stderr, "MCP context not imported: %s\n", e->text);
            else puts("MCP reference data committed. Submit a user message explicitly to use it.");
            json_object_put(selection); o.mcp_refresh = false;
          }
          o.busy = false;
        }
      }
      else if (input[0] == '/') puts("Unknown session command.");
      else if (length) {
        if (!o.ready) puts("Attach with lie-agent first to initialize this session's credentials.");
        else if (pending_count(&o, e)) puts("Message not submitted: complete the pending tool calls first.");
        else {
          /* An approval retained for /continue belongs to the interrupted
           * work. A new user request starts a fresh invocation policy scope. */
          o.options.allow_write = o.options.allow_command = false;
          run_owner(&o, input, e);
        }
      }
      memmove(input, input+consumed, used-consumed); used -= consumed; input[used] = 0;
      prompt_visible = false;
      if (o.stop || stop_signal) break;
    }
    if (used == 256u*1024u) { puts("Input exceeds 256 KiB; discard this line and retry."); used = 0; prompt_visible = false; discarding = true; }
  }
  result = o.fatal ? 1 : 0;
done:
  while (o.options.codemode) {
    o.stop = true;
    (void)owner_state(&o,"stopping",e);
    int retired = la_codemode_close(&o.options.codemode,&store,retirement_tick,&o,e);
    if (retired < 0) { fprintf(stderr,"Codemode retirement: %s\n",e->text); result = 1; }
    if (retired <= 0) break;
    (void)owner_state(&o,"retirement_blocked",e);
    struct pollfd unused = {-1,0,0}; (void)poll(&unused,0,20);
  }
  while (o.options.extensions) {
    o.stop = true;
    (void)owner_state(&o, "stopping", e);
    int retired = la_extensions_close(&o.options.extensions, retirement_tick, &o, e);
    if (retired < 0) { fprintf(stderr, "Extension retirement: %s\n", e->text); result = 1; }
    if (retired <= 0) break;
    (void)owner_state(&o, "retirement_blocked", e);
    struct pollfd unused = {-1, 0, 0}; (void)poll(&unused, 0, 20);
  }
  while (o.options.mcp) {
    o.stop = true;
    (void)owner_state(&o, "stopping", e);
    int retired = la_mcp_registry_close(&o.options.mcp, &store, retirement_tick, &o, e);
    if (retired < 0) { fprintf(stderr, "MCP retirement: %s\n", e->text); result = 1; }
    if (retired <= 0) break;
    (void)owner_state(&o, "retirement_blocked", e);
    struct pollfd unused = {-1, 0, 0}; (void)poll(&unused, 0, 20);
  }
  if (o.host) {
    o.stop = true; stop_signal = cancel_signal = 0;
    (void)owner_state(&o, "stopping", e);
    int previous = 0;
    for (;;) {
      if (o.control) la_control_poll(o.control);
      la_observer_poll(o.observer);
      bool retry = o.retry_retirement || stop_signal || cancel_signal;
      o.retry_retirement = false; stop_signal = cancel_signal = 0;
      int retired = la_host_shutdown(o.host, retry, e);
      if (retired != previous || retired <= 0) {
        json_object *status = la_host_status(o.host);
        if (retired < 0 || o.fatal) result = 1;
        if (status && retired <= 0) json_object_object_add(status, "process_exit_code", json_object_new_int(result));
        if (status && la_store_event(&store, "native.retirement", NULL, status, e)) result = 1;
        json_object_put(status);
        (void)owner_state(&o, retired == 2 ? "retirement_blocked" : "stopping", e);
      }
      if (retired <= 0) { if (retired < 0 || o.fatal) result = 1; break; }
      if (retired == 2 && previous != 2) fprintf(stderr, "%s\n", e->text);
      previous = retired;
      struct pollfd unused = {-1, 0, 0}; (void)poll(&unused, 0, 20);
    }
    if (la_host_destroy(o.host)) result = 1;
  }
  if (o.nonce[0] && la_store_state(&store, result ? "failed" : "stopped", o.nonce, e)) result = 1;
  la_observer_poll(o.observer);
  la_observer_close(&o.observer);
  la_control_close(o.control); free(input); json_object_put(config);
  OPENSSL_cleanse(o.api_key, sizeof(o.api_key)); la_store_close(&store);
  la_mcp_credentials_free(&o.mcp_credentials);
  return result;
}
