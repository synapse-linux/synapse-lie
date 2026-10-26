/* SPDX-License-Identifier: MIT */
#include "run.h"
#include "tools.h"
#include "session.h"
#include "backend_host.h"
#include "context.h"
#include "artifact.h"
#include "lifecycle.h"
#include "extensions.h"
#include "mcp_registry.h"
#include "mcp_context.h"
#include "codemode.h"
#include "discovery.h"
#include "observer.h"
#include "control.h"
#include "lie/core.h"
#include "lie/prefill.h"
#include <errno.h>
#include <limits.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t cancelled;
typedef struct {
  la_store *store;
  la_control *control;
  la_observer *observer;
  char nonce[LA_ID_BYTES];
} foreground_observation;
static foreground_observation *foreground;
static void poll_observer(void) {
  if (!foreground) return;
  la_control_poll(foreground->control);
  la_observer_poll(foreground->observer);
}
static void interrupt(int signal_number) { (void)signal_number; if (cancelled < SIG_ATOMIC_MAX) ++cancelled; }
static bool tick(void *context) { (void)context; poll_observer(); return !cancelled; }
static bool retirement_tick(void *context) { (void)context; poll_observer(); return true; }
static json_object *foreground_handle(void *context, json_object *request) {
  foreground_observation *o = context;
  const char *op = la_string(request, "op"), *session = la_string(request, "session");
  json_object *schema = NULL;
  json_object_object_get_ex(request, "schema", &schema);
  bool valid = json_object_is_type(schema, json_type_int) && json_object_get_int64(schema) == 1 &&
    op && session && !strcmp(session, o->store->id);
  json_object_object_foreach(request, key, value) {
    (void)value;
    if (strcmp(key, "schema") && strcmp(key, "op") && strcmp(key, "session") && strcmp(key, "nonce")) valid = false;
  }
  if (valid && strcmp(op, "status")) {
    const char *nonce = la_string(request, "nonce");
    valid = nonce && !strcmp(nonce, o->nonce);
  }
  if (valid && !strcmp(op, "observer")) return la_observer_info(o->observer);
  if (valid && (!strcmp(op, "stop") || !strcmp(op, "cancel"))) interrupt(SIGTERM);
  else if (valid && strcmp(op, "status")) valid = false;
  json_object *reply = json_object_new_object();
  if (!valid) { json_object_object_add(reply, "error", json_object_new_string("invalid_request")); return reply; }
  la_error ignored = {{0}};
  json_object *snapshot = la_store_snapshot(o->store, &ignored);
  const char *state = la_string(snapshot, "state");
  json_object_object_add(reply, "schema", json_object_new_int(1));
  json_object_object_add(reply, "session", json_object_new_string(o->store->id));
  json_object_object_add(reply, "nonce", json_object_new_string(o->nonce));
  json_object_object_add(reply, "pid", json_object_new_int64(getpid()));
  json_object_object_add(reply, "state", json_object_new_string(cancelled ? "stopping" : state ? state : "starting"));
  json_object_object_add(reply, "busy", json_object_new_boolean(true));
  json_object_object_add(reply, "updated_ms", json_object_new_int64(la_now_ms()));
  json_object_put(snapshot); return reply;
}

static void usage(void) {
  fputs("Usage: lie-agent [options]             Select a project session\n"
       "       lie-agent new [options]         Create a persistent tmux session\n"
       "       lie-agent sessions [options]    List this project's sessions\n"
       "       lie-agent attach ID [options]   Attach to a live session\n"
       "       lie-agent resume ID [options]   Restart from durable history\n"
       "       lie-agent stop ID [options]     Stop the owned session\n"
       "       lie-agent effects ID [options]  Inspect pending or one settled effect\n"
       "       lie-agent reconcile ID [opts]  Record an operator resolution\n"
       "       lie-agent artifacts ID [opts] List or prune session artifacts\n"
       "       lie-agent artifact ID [opts]  Read a verified artifact range\n"
       "       lie-agent remove ID [opts]    Remove an ownerless, settled session\n"
       "       lie-agent removals [opts]     Inspect interrupted removals\n"
       "       lie-agent retention [opts]    Preview/configure/apply project retention\n"
       "       lie-agent storage [opts]      Inspect/configure workspace storage\n"
       "       lie-agent run [options]         Foreground non-interactive run\n"
       "       lie-agent tools\n"
       "       lie-agent discover [options]    Observe LIE services; optionally probe one\n"
       "       lie-agent observer ID [opts]    Locate a private session event stream\n"
       "       lie-agent mcp-catalog --mcp FILE [options]\n"
       "       lie-agent --version | --build-info\n\n"
       "Options:\n", stdout);
#if LIE_AGENT_NATIVE
  puts("Inference backend: NATIVE (selected at build time).\n"
       "  --model-path PATH    Absolute native model file path\n"
       "  --chunk N            Native prefill chunk (default: 2048)");
#else
  puts("Inference backend: REMOTE (selected at build time).\n"
       "  --endpoint URL       Complete HTTP Chat Completions URL");
#endif
  puts("  --model NAME         Provider model identifier\n"
       "  --context N          Declared model context tokens (default: 8192)\n"
       "  --prompt TEXT        New user message\n"
       "  --session ID         Resume the durable conversation\n"
       "  --workspace PATH     Explicit project directory\n"
       "  --state-dir PATH     Private absolute state directory\n"
       "  --api-key-env NAME   Credential variable (manual default: LIE_API_KEY)\n"
       "  --allow-write        Authorize native workspace patches for this run\n"
       "  --allow-command      Authorize native commands for this run\n"
       "  --jsonl              Emit versioned JSONL events\n"
       "  --name TEXT          Name a new session\n"
       "  --detach             Start new/resumed session without attaching\n"
       "  --take-control       Explicitly transfer input control on attach\n"
       "  --auto-compact       Summarize older history when context does not fit\n"
       "  --compact            Only compact an existing foreground --session\n"
       "  --operation ID       Inspect one full effect ID with effects\n"
       "  --report PATH        Explicit JSON report for reconcile (maximum 8 KiB)\n"
       "  --sha256 HASH        Artifact SHA256 for artifact\n"
       "  --offset N           Artifact byte offset (default: 0)\n"
       "  --limit N            Artifact range bytes (1..4096, default: 4096)\n"
       "  --unregistered       Inspect published objects without a journal reference\n"
       "  --prune              Remove only orphan objects; requires an offline session\n"
       "  --days N             Retention age in days (0 disables, maximum 3650)\n"
       "  --keep N             Preserve newest N sessions (default: 5)\n"
       "  --apply              Apply the displayed retention policy\n"
       "  --quota-bytes N      Set storage quota (64 MiB..1 TiB)\n"
       "  --adopt              Account existing ownerless workspace sessions\n"
       "  --max-turns N        Model request budget (1..128, default: 32)\n"
       "  --max-tokens N       Output tokens per request (1..65536, default: 2048)\n\n"
       "  --max-total-tokens N  Estimated prompt/output reservations per run (default: 262144)\n\n"
       "Persistent sessions require tmux >=3.2. LIE_AGENT_TMUX selects its binary.\n"
       "  --plugins FILE       Explicit trusted plugin profile (development)\n"
       "  --codemode FILE      Explicit C-owned codemode runtime profile\n"
       "  --window-ms N        Discovery poll window (1..60000, default: 1000)\n"
       "  --peer ID            Probe or select a peer for new/run (12+ hex digits)\n"
       "  --probe-timeout-ms N  Shared metadata GET budget (1..10000, default: 2000)\n"
       "  --observe            Enable authenticated loopback snapshot/SSE observation\n"
       "  --observer-port N    Local observer port (0 chooses an ephemeral port)\n"
       "Discovered peers send no API key unless --api-key-env is explicit.\n"
       "  --mcp FILE           Explicit MCP servers and tool policy (development)\n"
       "  --mcp-context FILE   Explicit resource/prompt selection for this run\n"
       "The inference backend is fixed at build time. See --build-info for this binary.");
}

static int number(const char *s, unsigned max, unsigned *out) {
  if (!s || !*s || *s == '-' || *s == '+') return -1;
  errno = 0; char *end = NULL; unsigned long n = strtoul(s, &end, 10);
  if (errno || *end || !n || n > max) return -1;
  *out = (unsigned)n; return 0;
}

int main(int argc, char **argv) {
  if (argc == 2 && !strcmp(argv[1], "--version")) { puts("lie-agent " LA_VERSION); return 0; }
  if (argc == 2 && !strcmp(argv[1], "--build-info")) {
    puts("{\"schema\":1,\"product\":\"lie-agent\",\"version\":\"" LA_VERSION
         "\",\"inference_backend\":\""
#if LIE_AGENT_NATIVE
         "NATIVE"
#else
         "REMOTE"
#endif
         "\"}"); return 0;
  }
  if (argc == 2 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "help"))) { usage(); return 0; }
  la_error e = {{0}};
  if (argc == 2 && !strcmp(argv[1], "tools")) {
    json_object *catalog = la_tool_catalog(&e);
    if (!catalog) { fprintf(stderr, "%s\n", e.text); return 1; }
    puts(json_object_to_json_string_ext(catalog, JSON_C_TO_STRING_PRETTY)); json_object_put(catalog); return 0;
  }
  int first = 1;
  const char *command = "select";
  if (argc > 1 && argv[1][0] != '-') { command = argv[1]; first = 2; }
  if (strcmp(command, "select") && strcmp(command, "run") && strcmp(command, "new") && strcmp(command, "sessions") &&
      strcmp(command, "attach") && strcmp(command, "resume") && strcmp(command, "stop") &&
      strcmp(command, "effects") && strcmp(command, "reconcile") &&
      strcmp(command, "artifacts") && strcmp(command, "artifact") &&
      strcmp(command, "remove") && strcmp(command, "removals") && strcmp(command, "retention") && strcmp(command, "storage") &&
      strcmp(command, "mcp-catalog") && strcmp(command, "discover") && strcmp(command, "observer") && strcmp(command, "_serve") && strcmp(command, "_attach")) {
    fprintf(stderr, "Unknown command: %s\n", command); return 2;
  }
  la_run_options options = {.api_key_env = "LIE_API_KEY", .max_turns = 32, .max_tokens = 2048, .tick = tick,
    .context_tokens = LA_DEFAULT_CONTEXT_TOKENS, .prefill_chunk = 2048, .max_total_tokens = LA_DEFAULT_RUN_TOKEN_BUDGET};
  options.endpoint = getenv("LIE_AGENT_ENDPOINT"); options.model = getenv("LIE_AGENT_MODEL");
  options.backend_type = la_backend_build(); options.model_path = getenv("LIE_AGENT_MODEL_PATH");
  if (getenv("LIE_AGENT_BACKEND")) {
    fprintf(stderr, "LIE_AGENT_BACKEND is no longer supported; select LIE_AGENT_BACKEND at CMake configure time\n");
    return 2;
  }
  const char *state_override = NULL, *workspace_override = NULL, *session_id = NULL;
  const char *name = NULL, *operation = NULL, *report = NULL;
  const char *artifact = NULL; unsigned artifact_offset = 0, artifact_limit = LA_ARTIFACT_PAGE_BYTES;
  bool prune = false, unregistered = false, artifact_range = false;
  bool detach = false, take_control = false;
  bool retention_update = false, apply = false; unsigned retention_days = UINT_MAX, retention_keep = UINT_MAX;
  bool quota_update = false, adopt = false; uint64_t quota_bytes = 0;
  unsigned discovery_window = 1000, probe_timeout = 2000;
  bool discovery_options = false; const char *peer = NULL;
  bool endpoint_explicit = false, model_explicit = false;
  bool model_path_explicit = false, key_env_explicit = false;
  bool observe_explicit = false, observer_port_explicit = false;
  for (int i = first; i < argc; ++i) {
    const char *key = argv[i];
    if (key[0] != '-' && !session_id && (!strcmp(command, "attach") || !strcmp(command, "resume") || !strcmp(command, "stop") ||
        !strcmp(command, "effects") || !strcmp(command, "reconcile") || !strcmp(command, "artifacts") || !strcmp(command, "artifact") || !strcmp(command, "observer") || !strcmp(command, "remove"))) { session_id = key; continue; }
    if (!strcmp(key, "--help")) { usage(); return 0; }
    if (!strcmp(key, "--backend")) {
      fprintf(stderr, "--backend is no longer supported; inference backend is selected at build time\n"); return 2;
    }
    if (!strcmp(key, "--allow-write")) { options.allow_write = true; continue; }
    if (!strcmp(key, "--allow-command")) { options.allow_command = true; continue; }
    if (!strcmp(key, "--jsonl")) { options.jsonl = true; continue; }
    if (!strcmp(key, "--observe")) { options.observe = true; observe_explicit = true; continue; }
    if (!strcmp(key, "--detach")) { detach = true; continue; }
    if (!strcmp(key, "--take-control")) { take_control = true; continue; }
    if (!strcmp(key, "--auto-compact")) { options.auto_compact = true; continue; }
    if (!strcmp(key, "--compact")) { options.compact_only = true; continue; }
    if (!strcmp(key, "--prune")) { prune = true; continue; }
    if (!strcmp(key, "--unregistered")) { unregistered = true; continue; }
    if (!strcmp(key, "--apply")) { apply = true; continue; }
    if (!strcmp(key, "--adopt")) { adopt = true; continue; }
    if (!strcmp(key, "--attach-view")) continue;
    if (i+1 == argc) { fprintf(stderr, "Missing value for %s\n", key); return 2; }
    const char *value = argv[++i];
    if (!strcmp(key, "--endpoint")) { options.endpoint = value; endpoint_explicit = true; }
    else if (!strcmp(key, "--model")) { options.model = value; model_explicit = true; }
    else if (!strcmp(key, "--model-path")) { options.model_path = value; model_path_explicit = true; }
    else if (!strcmp(key, "--observer-port")) {
      observer_port_explicit = true;
      if (!strcmp(value, "0")) options.observer_port = 0;
      else if (number(value, 65535, &options.observer_port)) { fprintf(stderr, "Invalid observer port\n"); return 2; }
    }
    else if (!strcmp(key, "--plugins")) options.plugins_profile = value;
    else if (!strcmp(key, "--mcp")) options.mcp_profile = value;
    else if (!strcmp(key, "--codemode")) options.codemode_profile = value;
    else if (!strcmp(key, "--mcp-context")) options.mcp_context_file = value;
    else if (!strcmp(key, "--window-ms")) {
      discovery_options = true;
      if (number(value, 60000, &discovery_window)) { fprintf(stderr, "Invalid discovery window\n"); return 2; }
    }
    else if (!strcmp(key, "--probe-timeout-ms")) {
      discovery_options = true;
      if (number(value, 10000, &probe_timeout)) { fprintf(stderr, "Invalid probe timeout\n"); return 2; }
    }
    else if (!strcmp(key, "--peer")) {
      if (peer) { fprintf(stderr, "Duplicate discovery peer\n"); return 2; }
      discovery_options = true; peer = value;
    }
    else if (!strcmp(key, "--context")) { if (number(value, LIE_CORE_MAX_CONTEXT, &options.context_tokens)) { fprintf(stderr, "Invalid native context\n"); return 2; } }
    else if (!strcmp(key, "--chunk")) {
      if (!la_backend_is_native(&options)) { fprintf(stderr, "--chunk requires a NATIVE build\n"); return 2; }
      if (number(value, LIE_PREFILL_MAX_CHUNK, &options.prefill_chunk)) { fprintf(stderr, "Invalid native chunk\n"); return 2; } }
    else if (!strcmp(key, "--prompt")) options.prompt = value;
    else if (!strcmp(key, "--session")) session_id = value;
    else if (!strcmp(key, "--state-dir")) state_override = value;
    else if (!strcmp(key, "--workspace")) workspace_override = value;
    else if (!strcmp(key, "--api-key-env")) { options.api_key_env = value; key_env_explicit = true; }
    else if (!strcmp(key, "--name")) name = value;
    else if (!strcmp(key, "--quota-bytes")) {
      char *end = NULL; errno = 0;
      unsigned long long parsed = strtoull(value, &end, 10);
      if (!*value || strspn(value, "0123456789") != strlen(value) || errno || !end || *end || parsed < LA_QUOTA_MIN_BYTES || parsed > LA_QUOTA_MAX_BYTES) {
        fprintf(stderr, "Invalid workspace quota bytes\n"); return 2;
      }
      quota_update = true; quota_bytes = (uint64_t)parsed;
    }
    else if (!strcmp(key, "--operation")) operation = value;
    else if (!strcmp(key, "--report")) report = value;
    else if (!strcmp(key, "--sha256")) artifact = value;
    else if (!strcmp(key, "--days")) {
      retention_update = true;
      if (!strcmp(value, "0")) retention_days = 0;
      else if (number(value, 3650, &retention_days)) { fprintf(stderr, "Invalid retention days\n"); return 2; }
    }
    else if (!strcmp(key, "--keep")) {
      retention_update = true;
      if (!strcmp(value, "0")) retention_keep = 0;
      else if (number(value, LA_RETENTION_SESSION_LIMIT, &retention_keep)) { fprintf(stderr, "Invalid retention keep count\n"); return 2; }
    }
    else if (!strcmp(key, "--offset")) {
      artifact_range = true;
      if (!strcmp(value, "0")) artifact_offset = 0;
      else if (number(value, LA_ARTIFACT_MAX_BYTES, &artifact_offset)) { fprintf(stderr, "Invalid artifact offset\n"); return 2; }
    }
    else if (!strcmp(key, "--limit")) {
      artifact_range = true;
      if (number(value, LA_ARTIFACT_PAGE_BYTES, &artifact_limit)) { fprintf(stderr, "Invalid artifact range limit\n"); return 2; }
    }
    else if (!strcmp(key, "--max-turns")) { if (number(value, 128, &options.max_turns)) { fprintf(stderr, "Invalid turn budget\n"); return 2; } }
    else if (!strcmp(key, "--max-tokens")) { if (number(value, 65536, &options.max_tokens)) { fprintf(stderr, "Invalid token budget\n"); return 2; } }
    else if (!strcmp(key, "--max-total-tokens")) { unsigned total; if (number(value, 16777216, &total)) { fprintf(stderr, "Invalid run token budget\n"); return 2; } options.max_total_tokens = total; }
    else { fprintf(stderr, "Unknown option: %s\n", key); return 2; }
  }
  if ((operation && strcmp(command, "effects")) || (report && strcmp(command, "reconcile")) ||
      (!strcmp(command, "reconcile") && !report)) {
    fprintf(stderr, "--operation is for effects; reconcile requires --report PATH\n"); return 2;
  }
  if ((observe_explicit || observer_port_explicit) &&
      ((strcmp(command, "new") && strcmp(command, "run") && strcmp(command, "select")) ||
       (observer_port_explicit && !observe_explicit))) {
    fprintf(stderr, "Observer options require --observe with new or run\n"); return 2;
  }
  char root[LA_PATH_LIMIT], workspace_root[LA_PATH_LIMIT], workspace[LA_ID_BYTES], id[LA_ID_BYTES];
  bool discovery_command = !strcmp(command, "discover");
  bool discovery_new = !strcmp(command, "new") || !strcmp(command, "select") || !strcmp(command, "run");
  if (discovery_options && !discovery_command && (!peer || !discovery_new)) {
    fprintf(stderr, "Discovery options require discover or --peer with a new connection\n"); return 2;
  }
  size_t peer_length = peer ? strlen(peer) : 0;
  if (peer && (peer_length < 12 || peer_length > 64 || strspn(peer, "0123456789abcdef") != peer_length)) {
    fprintf(stderr, "Invalid discovery peer prefix\n"); return 2;
  }
  if (peer && !discovery_command) {
    if (session_id || endpoint_explicit || options.model_path ||
        la_backend_is_native(&options) ||
        (!strcmp(command, "run") && (!options.prompt || options.compact_only))) {
      fprintf(stderr, "Peer selection requires a new HTTP connection without --endpoint or --session\n"); return 2;
    }
    if (!key_env_explicit) options.api_key_env = "";
  }
  if (discovery_command) {
    la_discovery *directory = la_discovery_open(NULL,&e);
    if (!directory) { fprintf(stderr,"%s\n",e.text); return 1; }
    int rc = la_discovery_scan(directory,discovery_window,&e) ? 1 : 0;
    json_object *snapshot = la_discovery_snapshot(directory);
    if (peer && !rc) {
      json_object *probe = la_discovery_probe(directory,peer,probe_timeout,&e);
      if (!probe) rc = 1;
      else json_object_object_add(snapshot,"selected",probe);
    }
    if (snapshot) puts(json_object_to_json_string_ext(snapshot,options.jsonl ? JSON_C_TO_STRING_PLAIN : JSON_C_TO_STRING_PRETTY));
    else rc = 1;
    if (ferror(stdout)) rc = 1;
    json_object_put(snapshot); la_discovery_close(&directory);
    if (rc) fprintf(stderr,"%s\n",e.text);
    return rc;
  }
  if ((retention_update || apply) && strcmp(command, "retention")) { fprintf(stderr, "--days, --keep and --apply are for retention\n"); return 2; }
  if ((quota_update || adopt) && strcmp(command, "storage")) { fprintf(stderr, "--quota-bytes and --adopt are for storage\n"); return 2; }
  if ((artifact && strcmp(command, "artifact")) || (!strcmp(command, "artifact") && !artifact) ||
      (artifact_range && strcmp(command, "artifact")) || (prune && strcmp(command, "artifacts")) ||
      (unregistered && strcmp(command, "artifacts") && strcmp(command, "artifact"))) {
    fprintf(stderr, "Use artifact ID --sha256 HASH [--offset N --limit N]; --prune is for artifacts\n"); return 2;
  }
  if (options.compact_only && (strcmp(command, "run") || !session_id || options.prompt || options.mcp_context_file)) {
    fprintf(stderr, "--compact requires run --session ID without --prompt\n"); return 2;
  }
  if (options.mcp_context_file && ((strcmp(command, "run") && strcmp(command, "new") && strcmp(command, "select")) || !options.prompt)) {
    fprintf(stderr, "--mcp-context requires a new user --prompt in run or new\n"); return 2;
  }
  la_discovery_choice connection = {0};
  if (peer && !strcmp(command, "run")) {
    if (la_discovery_choose(peer, discovery_window, probe_timeout, options.model,
                             !!*options.api_key_env, &connection, &e)) {
      fprintf(stderr, "%s\n", e.text); return 1;
    }
    options.endpoint = connection.endpoint; options.backend_type = "http";
    options.discovery = &connection; options.discovery_fresh = true;
  }
  if (la_state_root(state_override, root, &e)) { fprintf(stderr, "%s\n", e.text); return 1; }
  if (!strcmp(command, "_serve")) {
    if (!session_id || !la_valid_id(session_id)) { fprintf(stderr, "Invalid internal session ID\n"); return 2; }
    int rc = la_session_serve(root, session_id, &e);
    if (rc) fprintf(stderr, "%s\n", e.text);
    return rc;
  }
  if (la_workspace_root(workspace_override, workspace_root, &e)) { fprintf(stderr, "%s\n", e.text); return 1; }
  options.workspace = workspace_root;
  if (!strcmp(command, "mcp-catalog")) {
    struct sigaction interrupt_action = {.sa_handler = interrupt}; sigemptyset(&interrupt_action.sa_mask);
    sigaction(SIGINT, &interrupt_action, NULL); sigaction(SIGTERM, &interrupt_action, NULL); signal(SIGPIPE, SIG_IGN);
    int rc = la_mcp_registry_open(&options.mcp, options.mcp_profile, workspace_root, -1, NULL, tick, NULL, &e) ? 1 : 0;
    json_object *catalog = !rc ? la_mcp_registry_data_catalog(options.mcp, &e) : NULL;
    if (!catalog) rc = 1;
    else { puts(json_object_to_json_string_ext(catalog, options.jsonl ? JSON_C_TO_STRING_PLAIN : JSON_C_TO_STRING_PRETTY)); if (ferror(stdout)) rc = 1; }
    json_object_put(catalog);
    while (options.mcp) {
      int retired = la_mcp_registry_close(&options.mcp, NULL, NULL, NULL, &e);
      if (retired < 0) rc = 1;
      if (retired <= 0) break;
      struct timespec delay = {0, 20000000}; nanosleep(&delay, NULL);
    }
    if (rc) fprintf(stderr, "%s\n", e.text);
    return rc;
  }
  char instruction_cwd[LA_PATH_LIMIT];
  if (!getcwd(instruction_cwd, sizeof(instruction_cwd))) { fprintf(stderr, "Cannot determine instruction scope\n"); return 1; }
  size_t prefix = strlen(workspace_root);
  options.instruction_cwd = !strncmp(workspace_root, instruction_cwd, prefix) &&
    (prefix == 1 || !instruction_cwd[prefix] || instruction_cwd[prefix] == '/') ? instruction_cwd : workspace_root;
  if (strcmp(command, "run")) {
    la_session_cli_options cli = {.id = session_id, .name = name, .operation = operation, .report = report,
      .detach = detach, .take_control = take_control, .artifact = artifact, .offset = artifact_offset,
      .limit = artifact_limit, .prune = prune, .unregistered = unregistered};
    cli.retention_update = retention_update; cli.apply = apply; cli.retention_days = retention_days; cli.retention_keep = retention_keep;
    cli.quota_update = quota_update; cli.quota_bytes = quota_bytes; cli.adopt = adopt;
    cli.peer = peer; cli.discovery_window = discovery_window; cli.probe_timeout = probe_timeout;
    int rc = la_session_command(command, root, workspace_root, &options, &cli, &e);
    if (rc) fprintf(stderr, "%s\n", e.text);
    return rc;
  }
  if ((!session_id && !options.prompt) ||
      (session_id && !la_valid_id(session_id))) {
    fprintf(stderr, "A valid prompt or session ID is required\n"); return 2;
  }
  if (!session_id && la_backend_validate(&options, &e)) { fprintf(stderr, "%s\n", e.text); return 2; }
  struct sigaction action = {.sa_handler = interrupt}; sigemptyset(&action.sa_mask);
  sigaction(SIGINT, &action, NULL); sigaction(SIGTERM, &action, NULL);
  signal(SIGPIPE, SIG_IGN);
  sqlite3 *index = NULL;
  if (la_index_open(root, &index, &e) || la_workspace(index, workspace_root, workspace, &e)) {
    fprintf(stderr, "%s\n", e.text); sqlite3_close(index); return 1;
  }
  int rc = 0;
  if (session_id) {
    json_object *info = la_session_info(index, session_id, &e);
    if (!info || strcmp(la_string(info, "workspace"), workspace)) {
      la_fail(&e, "Session does not belong to this workspace"); rc = 1;
    } else strcpy(id, session_id);
    json_object_put(info);
  } else rc = la_session_create(root, index, workspace, "Foreground session", workspace_root, id, &e);
  sqlite3_close(index);
  if (rc) { fprintf(stderr, "%s\n", e.text); return 1; }
  la_store store;
  if (la_store_open(&store, root, id, &e)) { fprintf(stderr, "%s\n", e.text); return 1; }
  if (!options.jsonl) fprintf(stderr, "Session: %s\n", id);
  la_backend_host *host = NULL;
  foreground_observation observation = {.store = &store};
  json_object *saved_config = session_id ? la_store_metadata_get(&store, "config", &e) : NULL;
  if (saved_config && la_backend_match(la_string(saved_config, "backend"), &e)) rc = 2;
  if (saved_config && !options.plugins_profile) options.plugins_profile = la_string(saved_config, "plugins_profile");
  if (saved_config && !options.mcp_profile) options.mcp_profile = la_string(saved_config, "mcp_profile");
  if (saved_config && !options.codemode_profile) options.codemode_profile = la_string(saved_config, "codemode_profile");
  if (saved_config) {
    bool enabled; unsigned port;
    if (la_observer_options(saved_config, &enabled, &port, &e)) rc = 1;
    else if (!observe_explicit) { options.observe = enabled; options.observer_port = port; }
  }
  json_object *saved_selection = NULL;
  if (!rc && saved_config && json_object_object_get_ex(saved_config, "discovery", &saved_selection)) {
    if (la_discovery_choice_load(saved_selection, &connection, &e) ||
        la_discovery_choice_match(&connection, la_string(saved_config, "endpoint"),
                                   la_string(saved_config, "model"), la_string(saved_config, "api_key_env"), &e)) rc = 1;
    else if (!la_string(saved_config, "backend") || strcmp(la_string(saved_config, "backend"), "http") ||
             la_string(saved_config, "model_path")) {
      la_fail(&e, "Invalid backend in saved discovery connection"); rc = 1;
    }
    else if ((endpoint_explicit && strcmp(options.endpoint, connection.endpoint)) ||
             (model_explicit && strcmp(options.model, connection.model)) ||
             model_path_explicit ||
             (key_env_explicit && (!la_string(saved_config, "api_key_env") ||
                                  strcmp(options.api_key_env, la_string(saved_config, "api_key_env"))))) {
      la_fail(&e, "Saved discovery connection cannot be retargeted; create a new session"); rc = 1;
    } else {
      options.endpoint = connection.endpoint; options.model = connection.model;
      options.backend_type = "http"; options.model_path = NULL;
      options.api_key_env = la_string(saved_config, "api_key_env");
      options.discovery = &connection;
    }
    if (rc) fprintf(stderr, "%s\n", e.text);
  }
  if (!rc && la_backend_validate(&options, &e)) rc = 2;
  if (!rc) rc = la_session_profile(&store, &options, false, &e) ? 1 : 0;
  if (!rc && options.observe) {
    if (la_id(observation.nonce, &e) || la_store_state(&store, "starting", observation.nonce, &e)) rc = 1;
    else {
      options.owner_nonce = observation.nonce;
      observation.control = la_control_open(root, id, foreground_handle, &observation, &e);
      observation.observer = observation.control ? la_observer_open(&store, observation.nonce, options.observer_port, &e) : NULL;
      if (!observation.observer) rc = 1;
      else foreground = &observation;
    }
  }
  if (!rc && la_extensions_open(&options.extensions, options.plugins_profile, options.workspace, store.lock_fd, tick, NULL, &e)) rc = 1;
  if (!rc && la_mcp_registry_open(&options.mcp, options.mcp_profile, options.workspace, store.lock_fd, NULL, tick, NULL, &e)) rc = 1;
  if (!rc && la_codemode_open(&options.codemode, options.codemode_profile, options.workspace, store.lock_fd, tick, NULL, &e)) rc = 1;
  if (!rc && la_backend_is_native(&options)) rc = la_host_open(&host, root, &options, &e) ? 1 : 0;
  if (!rc) rc = la_run(&store, &options, &e);
  while (options.codemode) {
    int retired = la_codemode_close(&options.codemode, &store, retirement_tick, NULL, &e);
    if (retired < 0 && !rc) rc = 1;
    if (retired <= 0) break;
    struct timespec delay = {0,20000000}; nanosleep(&delay,NULL);
  }
  while (options.extensions) {
    int retired = la_extensions_close(&options.extensions, retirement_tick, NULL, &e);
    if (retired < 0 && !rc) rc = 1;
    if (retired <= 0) break;
    struct timespec delay = {0, 20000000}; nanosleep(&delay, NULL);
  }
  while (options.mcp) {
    int retired = la_mcp_registry_close(&options.mcp, &store, retirement_tick, NULL, &e);
    if (retired < 0 && !rc) rc = 1;
    if (retired <= 0) break;
    struct timespec delay = {0, 20000000}; nanosleep(&delay, NULL);
  }
  if (host) {
    sig_atomic_t observed = cancelled;
    bool retry = false; int previous = 0;
    if (options.observe && la_store_state(&store, "stopping", observation.nonce, &e)) rc = 1;
    for (;;) {
      poll_observer();
      int retired = la_host_shutdown(host, retry, &e); retry = false;
      if (retired != previous || retired <= 0) {
        if (options.observe && la_store_state(&store, retired == 2 ? "retirement_blocked" : "stopping",
                                               observation.nonce, &e)) rc = 1;
        json_object *status = la_host_status(host);
        if (retired < 0) rc = 1;
        if (status && retired <= 0) json_object_object_add(status, "process_exit_code", json_object_new_int(rc));
        if (status && la_store_publish(&store, "native.retirement", NULL, status, options.jsonl, &e)) rc = 1;
        json_object_put(status);
      }
      if (retired <= 0) { if (retired < 0) rc = 1; break; }
      if (retired == 2 && previous != 2)
        fprintf(stderr, "%s\nSend SIGINT or SIGTERM again to authorize one retirement retry.\n", e.text);
      previous = retired;
      if (cancelled != observed) { observed = cancelled; retry = true; }
      struct timespec delay = {0, 20000000}; nanosleep(&delay, NULL);
    }
    if (la_host_destroy(host)) { la_fail(&e, "Native host still owns live resources"); rc = 1; }
    json_object *snapshot = la_store_snapshot(&store, &e);
    const char *nonce = la_string(snapshot, "nonce");
    if (nonce && la_store_state(&store, rc == 1 ? "failed" : "stopped", nonce, &e)) rc = 1;
    json_object_put(snapshot);
  }
  poll_observer();
  foreground = NULL;
  la_observer_close(&observation.observer);
  la_control_close(observation.control);
  json_object_put(saved_config); la_store_close(&store);
  if (rc && (!options.jsonl || rc == 2) && !options.plugins_profile && !options.mcp_profile && !options.codemode_profile) fprintf(stderr, "%s\n", e.text);
  else if (rc && (options.plugins_profile || options.mcp_profile || options.codemode_profile)) {
    json_object *diagnostic = json_object_new_string(e.text);
    fprintf(stderr, "%s\n", json_object_to_json_string_ext(diagnostic, JSON_C_TO_STRING_PLAIN));
    json_object_put(diagnostic);
  }
  return rc;
}
