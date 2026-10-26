/* SPDX-License-Identifier: MIT */
#include "run.h"
#include "http_backend.h"
#include "tools.h"
#include "context.h"
#include "compact.h"
#include "artifact.h"
#include "storage.h"
#include "extensions.h"
#include "registry.h"
#include "mcp_context.h"
#include "discovery.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct sdk_scope sdk_scope;
typedef struct {
  la_store *store;
  const la_run_options *options;
  la_registry registry;
  char run[LA_ID_BYTES], nonce[LA_ID_BYTES];
  bool cancelled;
  bool context_refused;
  bool storage_refused;
  uint64_t reserved_tokens;
  unsigned requests;
  json_object *plugin_prompt;
  sdk_scope *active_scope;
  const char *observed;
  bool callback_unknown;
  char unknown_callback[LA_ID_BYTES];
} run_context;

static json_object *object_field(json_object *o, const char *key) {
  json_object *value = NULL; json_object_object_get_ex(o, key, &value); return value;
}

static void terminal_text(const char *s) {
  for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
    if ((*p >= 32 && *p != 127) || *p == '\n' || *p == '\t') fputc(*p, stdout);
    else fprintf(stdout, "\\x%02x", *p);
  }
  fflush(stdout);
}

static int emit(run_context *r, const char *kind, json_object *data, la_error *e) {
  if (la_store_publish(r->store, kind, r->run, data, r->options->jsonl, e)) return -1;
  if (!r->options->jsonl && !strcmp(kind, "output.delta")) {
    const char *text = la_string(data, "text");
    if (text) terminal_text(text);
  } else if (!r->options->jsonl && !strcmp(kind, "tool.started")) {
    fprintf(stderr, "Tool: %s\n", la_string(data, "name"));
  } else if (!r->options->jsonl && !strcmp(kind, "storage.budget") && json_object_get_boolean(object_field(data, "warning"))) {
    fprintf(stderr, "Storage quota warning: %llu of %llu bytes reserved.\n",
      (unsigned long long)json_object_get_uint64(object_field(data, "charged_bytes")),
      (unsigned long long)json_object_get_uint64(object_field(data, "limit_bytes")));
  }
  if (ferror(stdout)) { la_fail(e, "Cannot write agent output"); return -1; }
  return 0;
}

static bool tick(void *opaque) {
  run_context *r = opaque;
  if (r->options->tick && !r->options->tick(r->options->tick_context)) r->cancelled = true;
  la_error ignored = {{0}}; (void)la_mcp_registry_poll(r->options->mcp, &ignored);
  return !r->cancelled;
}
static int registry_sync(run_context *r, bool access, la_error *e) {
  if (!r->options->mcp) return 0;
  if (r->active_scope) { la_fail(e, "MCP refresh is unavailable inside an effect scope"); return 1; }
  const char *generation = la_mcp_registry_generation(r->options->mcp); char previous[65] = "";
  if (generation) snprintf(previous, sizeof(previous), "%s", generation);
  if (la_mcp_registry_refresh(r->options->mcp, access, tick, r, e)) return r->cancelled ? 130 : 1;
  generation = la_mcp_registry_generation(r->options->mcp);
  if (generation && strcmp(previous, generation)) {
    json_object *report = la_mcp_registry_report(r->options->mcp, e);
    int rc = !report || emit(r, "mcp.catalog", report, e); json_object_put(report); if (rc) return 1;
  }
  return 0;
}

static int set_state(run_context *r, const char *state, la_error *e) {
  if (la_store_state(r->store, state, r->nonce, e)) return -1;
  if (r->options->state_changed) r->options->state_changed(r->options->tick_context, state);
  return 0;
}

static int session_event(run_context *r, const char *type, int outcome, la_error *e) {
  json_object *event = json_object_new_object();
  json_object_object_add(event, "type", json_object_new_string(type));
  json_object_object_add(event, "session", json_object_new_string(r->store->id));
  json_object_object_add(event, "run", json_object_new_string(r->run));
  json_object_object_add(event, "nonce", json_object_new_string(r->nonce));
  json_object_object_add(event, "exit_code", json_object_new_int(outcome));
  int rc = la_extensions_session(r->options->extensions, r->store, r->run, event, tick, r, e);
  json_object_put(event); return rc;
}
static int after_tool(run_context *r, const char *operation, const char *effect_run, const char *name,
                        json_object *observed, la_tick progress, void *context, la_error *e) {
  if (!la_extensions_has_hook(r->options->extensions, "after_tool")) return 0;
  json_object *input = json_object_new_object();
  json_object_object_add(input, "name", json_object_new_string(name));
  json_object_object_add(input, "result", json_object_get(observed));
  const char *previous = r->observed; r->observed = operation;
  json_object *view = la_extensions_hook(r->options->extensions, r->store, effect_run, "after_tool", input, progress, context, e);
  r->observed = previous;
  int rc = !view ? -1 : json_object_equal(input, view) ? 0 : la_store_tool_view(r->store, operation, observed, view, e);
  json_object_put(input); json_object_put(view); return rc;
}

static int project_request(run_context *r, json_object *request, const char *purpose, la_error *e) {
  if (!r->options->extensions) return 0;
  json_object *context = la_extensions_contributions(r->options->extensions, r->store, r->run, "context", tick, r, e);
  if (!context) return -1;
  json_object *all = json_object_new_array();
  json_object *sources[] = {r->plugin_prompt, context};
  for (size_t kind = 0; kind < 2; ++kind) for (size_t i = 0; i < json_object_array_length(sources[kind]); ++i)
    json_object_array_add(all, json_object_get(json_object_array_get_idx(sources[kind], i)));
  json_object_put(context); size_t bytes;
  const char *encoded = json_object_to_json_string_length(all, JSON_C_TO_STRING_PLAIN, &bytes);
  if (!encoded || bytes > 131072 || json_object_array_length(all) > 64) {
    json_object_put(all); la_fail(e, "Combined plugin contributions exceed 64 items or 128 KiB"); return -1;
  }
  json_object *messages = object_field(request, "messages");
  if (json_object_array_length(all)) {
    static const char prefix[] = "Plugin prompt/context contributions (labelled data; no execution authorization):\n";
    char *content = malloc(sizeof(prefix)+bytes);
    if (!content) { json_object_put(all); la_fail(e, "Cannot allocate plugin contributions"); return -1; }
    memcpy(content, prefix, sizeof(prefix)-1); memcpy(content+sizeof(prefix)-1, encoded, bytes+1);
    json_object *message = json_object_new_object(), *projection = json_object_new_array();
    json_object_object_add(message, "role", json_object_new_string("user"));
    json_object_object_add(message, "content", json_object_new_string(content)); free(content);
    size_t at = 0, length = json_object_array_length(messages);
    for (; at < length; ++at) {
      json_object *m = json_object_array_get_idx(messages, at); const char *role = la_string(m, "role");
      if (!role || strcmp(role, "system")) break;
      json_object_array_add(projection, json_object_get(m));
    }
    json_object_array_add(projection, message);
    for (; at < length; ++at) json_object_array_add(projection, json_object_get(json_object_array_get_idx(messages, at)));
    json_object_object_add(request, "messages", projection); messages = projection;
    json_object *audit = json_object_new_object();
    json_object_object_add(audit, "purpose", json_object_new_string(purpose));
    json_object_object_add(audit, "items", json_object_get(all));
    int rc = la_store_event(r->store, "extension.contributions", r->run, audit, e); json_object_put(audit);
    if (rc) { json_object_put(all); return -1; }
  }
  json_object_put(all);
  if (la_extensions_has_hook(r->options->extensions, "before_request")) {
    json_object *draft = json_object_new_object(); json_object_object_add(draft, "messages", json_object_get(messages));
    size_t bytes = 0;
    if (!la_extensions_hook_fits(r->options->extensions, "before_request", draft, &bytes)) {
      json_object *limit = json_object_new_object();
      json_object_object_add(limit, "hook", json_object_new_string("before_request"));
      json_object_object_add(limit, "purpose", json_object_new_string(purpose));
      json_object_object_add(limit, "frame_bytes", json_object_new_uint64(bytes));
      json_object_object_add(limit, "limit_bytes", json_object_new_uint64(LA_RUNNER_FRAME_LIMIT));
      json_object_object_add(limit, "hook_dispatched", json_object_new_boolean(false));
      int rc = emit(r, "context.extension_limit", limit, e) ? 1 : 3;
      json_object_put(limit); json_object_put(draft);
      r->context_refused = true;
      if (rc == 3) la_fail(e, "Plugin before_request input exceeds its frame budget; compact history or change the plugin profile");
      return rc;
    }
    json_object *projection = la_extensions_hook(r->options->extensions, r->store, r->run, "before_request", draft, tick, r, e);
    json_object_put(draft); if (!projection) return -1;
    json_object_object_add(request, "messages", json_object_get(object_field(projection, "messages")));
    int rc = la_store_event(r->store, "extension.request_projection", r->run, projection, e); json_object_put(projection);
    if (rc) return -1;
  }
  json_object *annotation = NULL;
  int rc = la_store_tool_views_publish(r->store, r->run, &annotation, e);
  if (!rc && annotation) json_object_array_add(object_field(request, "messages"), annotation);
  else json_object_put(annotation);
  return rc;
}

typedef struct {
  run_context *run;
  const char *effect_run, *instructions;
  int64_t deadline;
  unsigned calls;
  bool unknown, refused;
  char refusal[512];
} sdk_tree;
struct sdk_scope {
  sdk_tree *tree;
  const char *parent, *caller;
  unsigned depth;
};

static bool sdk_tick(void *opaque) {
  sdk_tree *tree = opaque;
  return tick(tree->run) && !tree->unknown && la_monotonic_ms() < tree->deadline;
}
static void sdk_refuse(sdk_tree *tree, const char *message) {
  if (!tree->refused) snprintf(tree->refusal, sizeof(tree->refusal), "%s", message);
  tree->refused = true;
}
static json_object *sdk_failure(const char *code, const char *message, const char *operation) {
  json_object *result = json_object_new_object();
  json_object_object_add(result, "source", json_object_new_string("core_sdk"));
  json_object_object_add(result, "error", json_object_new_string(code));
  json_object_object_add(result, "message", json_object_new_string(message));
  json_object_object_add(result, "operation", json_object_new_string(operation));
  json_object_object_add(result, "execution_started", json_object_new_boolean(false));
  json_object_object_add(result, "outcome_unknown", json_object_new_boolean(false));
  json_object_object_add(result, "execution_replayed", json_object_new_boolean(false)); return result;
}
static json_object *sdk_dispatch(void *opaque, uint64_t call, const char *requested, json_object *arguments, la_error *e) {
  sdk_scope *scope = opaque; sdk_tree *tree = scope->tree; run_context *r = tree->run;
  if (tree->unknown || tree->refused) { la_fail(e, "SDK tree admission stopped: %s", tree->refusal); return NULL; }
  if (!sdk_tick(tree) || scope->depth >= LA_EFFECT_DEPTH_LIMIT || tree->calls >= LA_EFFECT_CHILD_LIMIT) {
    la_fail(e, "SDK root deadline, cancellation, depth or call budget exhausted"); sdk_refuse(tree, e->text);
    json_object *audit = sdk_failure("admission_limit", e->text, scope->parent);
    json_object_object_add(audit, "sdk_call", json_object_new_uint64(call));
    (void)emit(r, "tool.sdk.refused", audit, e); json_object_put(audit); return NULL;
  }
  ++tree->calls;
  char operation[LA_ID_BYTES], call_id[48], instruction_hash[65] = "";
  if (la_id(operation, e)) { sdk_refuse(tree, e->text); return NULL; }
  snprintf(call_id, sizeof(call_id), "sdk_%llu", (unsigned long long)call);
  json_object *proposal = json_object_new_object(), *transformed = NULL, *result = NULL, *saved = NULL, *artifact = NULL;
  json_object_object_add(proposal, "name", json_object_new_string(requested));
  json_object_object_add(proposal, "arguments", json_object_get(arguments));
  la_effect_class effect = LA_EFFECT_READ;
  const char *refusal = NULL;
  if (la_registry_validate(&r->registry, requested, arguments, &effect, e)) refusal = "invalid_tool_call";
  else {
    transformed = la_extensions_before_tool(r->options->extensions, r->store, tree->effect_run, proposal, sdk_tick, tree, e);
    if (!transformed) refusal = "before_tool_failed";
  }
  json_object *intent = transformed ? transformed : proposal;
  const char *name = la_string(intent, "name"); json_object *args = object_field(intent, "arguments");
  json_object_object_add(intent, "call_id", json_object_new_string(call_id));
  json_object_object_add(intent, "sdk_call", json_object_new_uint64(call));
  json_object_object_add(intent, "sdk_caller", json_object_new_string(scope->caller));
  if (tree->instructions) json_object_object_add(intent, "instructions_sha256", json_object_new_string(tree->instructions));
  if (!refusal && la_registry_validate(&r->registry, name, args, &effect, e)) refusal = "invalid_hook_proposal";
  if (!refusal) {
    json_object *identity = la_registry_identity(&r->registry, name, e);
    if (identity) json_object_object_add(intent, "registration", identity);
    else if (r->options->extensions || r->options->mcp || r->options->codemode) refusal = "registration_unavailable";
  }
  if (!refusal) {
    int guard = la_context_guard(r->store, r->options, intent, instruction_hash, e);
    if (guard) {
      refusal = guard == 1 ? "project_instructions_changed" : "instruction_scope_unavailable";
      if (guard == 1) la_fail(e, "Project guidance changed; review it in a fresh model proposal before retrying SDK work");
    }
  }
  if (!refusal && !(effect == LA_EFFECT_READ || (effect == LA_EFFECT_COMMAND ? r->options->allow_command : r->options->allow_write))) {
    refusal = "authorization_required";
    la_fail(e, "SDK tool requires explicit %s authorization: %s", effect == LA_EFFECT_COMMAND ? "command" : "write", name);
  }
  if (!refusal && strcmp(name, "read_artifact") && la_artifact_admit(r->store, e)) refusal = "storage_admission";
  if (!refusal && !sdk_tick(tree)) { refusal = "admission_limit"; la_fail(e, "SDK root deadline or cancellation reached before dispatch"); }
  if (la_effect_prepare_child(r->store, operation, scope->parent, tree->effect_run, intent, e)) {
    sdk_refuse(tree, e->text); goto done;
  }
  if (refusal) {
    char reason[512]; snprintf(reason, sizeof(reason), "%s", *e->text ? e->text : refusal);
    result = sdk_failure(refusal, reason, operation);
    if (la_effect_child_reject(r->store, operation, tree->effect_run, result, e)) tree->unknown = true;
    sdk_refuse(tree, reason); la_fail(e, "%s", reason); goto done;
  }
  if (la_effect_dispatch(r->store, operation, e)) { tree->unknown = true; goto done; }
  sdk_scope child = {.tree = tree, .parent = operation, .caller = name, .depth = scope->depth+1};
  la_tool_context context = {.workspace = r->options->workspace, .store = r->store,
    .tick = sdk_tick, .tick_context = tree, .sdk_dispatch = sdk_dispatch, .sdk_context = &child, .deadline_ms = tree->deadline};
  sdk_scope *previous_scope = r->active_scope; r->active_scope = &child;
  result = la_registry_execute(&r->registry, &context, name, args, e);
  r->active_scope = previous_scope;
  if (!result) result = sdk_failure("tool_failed", *e->text ? e->text : "Tool failed without a result", operation);
  json_object *unknown = object_field(result, "outcome_unknown");
  if (tree->unknown || (unknown && (!json_object_is_type(unknown, json_type_boolean) || json_object_get_boolean(unknown)))) {
    tree->unknown = true; goto done;
  }
  if (tree->refused) {
    json_object_put(result); result = sdk_failure("descendant_refused", tree->refusal, operation);
    /* The wrapper ran; only the refused descendant was known not to start. */
    json_object_object_add(result, "execution_started", json_object_new_boolean(true));
  }
  saved = !strcmp(name, "read_artifact") ? json_object_get(result) : la_artifact_externalize(r->store, result, &artifact, e);
  if (!saved || la_effect_child_result(r->store, operation, tree->effect_run, saved, artifact, e)) {
    tree->unknown = true; json_object_put(saved); saved = NULL; goto done;
  }
  if (!tree->refused && after_tool(r, operation, tree->effect_run, name, saved, sdk_tick, tree, e)) sdk_refuse(tree, e->text);
  if (tree->refused) { json_object_put(saved); saved = NULL; la_fail(e, "%s", tree->refusal); }
done:
  json_object_put(proposal); json_object_put(transformed); json_object_put(result); json_object_put(artifact);
  return saved;
}

typedef struct {
  run_context *run;
  const la_extension_callback *call;
  sdk_scope scope;
  const char *parent, *observed;
  bool prepared, dispatched;
  json_object *instructions;
} callback_scope;

static bool callback_tick(void *opaque) {
  callback_scope *scope = opaque;
  return sdk_tick(scope->scope.tree) && (!scope->call->progress || scope->call->progress(scope->call->progress_context));
}
static void callback_unknown(callback_scope *scope) {
  scope->scope.tree->unknown = true; scope->run->callback_unknown = true;
  strcpy(scope->run->unknown_callback, scope->call->id);
}
static json_object *callback_dispatch(void *opaque, uint64_t call, const char *name, json_object *args, la_error *e) {
  callback_scope *scope = opaque; sdk_tree *tree = scope->scope.tree; run_context *r = scope->run;
  if (!scope->prepared) {
    if (tree->refused || !callback_tick(scope) || scope->scope.depth > LA_EFFECT_DEPTH_LIMIT ||
        (scope->parent && tree->calls >= LA_EFFECT_CHILD_LIMIT)) {
      la_fail(e, "Callback SDK scope exceeds its deadline, cancellation or effect budget"); sdk_refuse(tree, e->text); return NULL;
    }
    if (!scope->parent) {
      scope->instructions = la_context_instructions(r->store, r->options, e);
      if (!scope->instructions) { sdk_refuse(tree, e->text); return NULL; }
      tree->instructions = la_string(scope->instructions, "sha256");
    }
    if (la_store_capacity(r->store, LA_RUNNER_FRAME_LIMIT+65536, 0, e) ||
        la_effect_callback_prepare(r->store, scope->call->id, scope->parent, tree->effect_run,
          scope->call->origin, scope->call->kind, scope->observed, scope->call->identity, e)) {
      sdk_refuse(tree, e->text); return NULL;
    }
    scope->prepared = true;
    if (scope->parent) ++tree->calls;
    if (la_effect_dispatch(r->store, scope->call->id, e)) { sdk_refuse(tree, e->text); return NULL; }
    scope->dispatched = true;
  }
  if (!scope->dispatched) { la_fail(e, "Callback group did not acquire execution ownership"); return NULL; }
  return sdk_dispatch(&scope->scope, call, name, args, e);
}

/* A pure data callback creates no effect node. The first SDK request records
 * and dispatches a typed group before any managed descendant can execute. */
static json_object *invoke_callback(void *opaque, const la_extension_callback *call, la_error *e) {
  run_context *r = opaque; sdk_scope *previous = r->active_scope;
  sdk_tree own = {.run = r, .effect_run = call->run, .deadline = la_monotonic_ms()+call->timeout_ms};
  sdk_tree *tree = previous ? previous->tree : &own;
  callback_scope scope = {.run = r, .call = call, .parent = previous ? previous->parent : NULL,
    .observed = !strcmp(call->kind, "after_tool") ? r->observed : NULL,
    .scope = {.tree = tree, .parent = call->id, .caller = call->origin, .depth = previous ? previous->depth+1 : 0}};
  int64_t saved_deadline = tree->deadline, deadline = la_monotonic_ms()+call->timeout_ms;
  if (deadline < tree->deadline) tree->deadline = deadline;
  int64_t remaining = tree->deadline-la_monotonic_ms();
  unsigned timeout = remaining > 0 ? (unsigned)remaining : 1;
  r->active_scope = &scope.scope;
  json_object *reply = la_runner_call(call->runner, call->operation, call->parameters, timeout,
    callback_tick, &scope, callback_dispatch, &scope, e);
  r->active_scope = previous;
  la_runner_phase phase = la_runner_last_phase(call->runner);
  if (scope.prepared) {
    if (tree->unknown || (scope.dispatched && !reply && phase == LA_RUNNER_CALL_SENT)) callback_unknown(&scope);
    else {
      json_object *result = json_object_new_object();
      json_object_object_add(result, "source", json_object_new_string("core_callback"));
      json_object_object_add(result, "execution_started", json_object_new_boolean(scope.dispatched));
      json_object_object_add(result, "outcome_unknown", json_object_new_boolean(false));
      json_object_object_add(result, "terminal_result_observed", json_object_new_boolean(phase == LA_RUNNER_CALL_TERMINAL));
      json_object_object_add(result, "sdk_refused", json_object_new_boolean(tree->refused));
      if (reply) json_object_object_add(result, "response", json_object_get(reply));
      if (!reply || tree->refused) json_object_object_add(result, "error", json_object_new_string(tree->refused ? tree->refusal : e->text));
      int rc = scope.dispatched ? la_effect_callback_result(r->store, call->id, result, e) :
        la_effect_callback_abort(r->store, call->id, result, e);
      json_object_put(result);
      if (rc) callback_unknown(&scope);
    }
  }
  if (tree->unknown || tree->refused) {
    json_object_put(reply); reply = NULL;
    if (tree->refused) la_fail(e, "%s", tree->refusal);
    else if (!*e->text) la_fail(e, "A callback SDK scope retains an unknown outcome");
  }
  tree->deadline = saved_deadline; json_object_put(scope.instructions); return reply;
}

static int pending(run_context *r, la_error *e) {
  json_object *a = la_effect_pending(r->store, e);
  if (!a) return 1;
  int rc = 0;
  for (size_t i = 0; i < json_object_array_length(a); ++i) {
    json_object *row = json_object_array_get_idx(a, i);
    const char *raw = la_string(row, "arguments");
    json_object *intent = raw ? la_json(raw, strlen(raw), e) : NULL;
    const char *state = la_string(row, "state"), *name = la_string(intent, "name"), *call_id = la_string(intent, "call_id");
    json_object *args = object_field(intent, "arguments");
    la_effect_class effect;
    if (!state || strcmp(state, "prepared")) {
      la_fail(e, "An interrupted operation has an unknown outcome; explicit reconciliation is required");
      if (intent) emit(r, "tool.outcome_unknown", intent, e);
      json_object_put(intent); rc = 3; break;
    }
    const char *kind = la_string(object_field(row, "relation"), "kind");
    if (object_field(object_field(row, "relation"), "parent") || (kind && !strcmp(kind, "callback"))) {
      la_fail(e, "Nested work or a callback cannot be resumed as a model tool; inspect effects and reconcile its tree");
      json_object_put(intent); rc = 3; break;
    }
    if (!intent || !call_id || !name) { json_object_put(intent); rc = 1; break; }
    rc = registry_sync(r, true, e);
    if (rc) { json_object_put(intent); break; }
    json_object *identity = la_registry_identity(&r->registry, name, e);
    json_object *recorded = object_field(intent, "registration");
    bool changed = (identity || recorded) && (!identity || !recorded || !json_object_equal(identity, recorded));
    json_object_put(identity);
    char instruction_hash[65] = "";
    int guard = changed ? 3 : la_context_guard(r->store, r->options, intent, instruction_hash, e);
    if (guard < 0) { json_object_put(intent); rc = 1; break; }
    if (guard) {
      json_object *result = json_object_new_object(), *message = json_object_new_object();
      json_object_object_add(result, "source", json_object_new_string("core_preflight"));
      json_object_object_add(result, "error", json_object_new_string(guard == 3 ? "tool_registration_changed" : guard == 1 ? "project_instructions_changed" : "instruction_scope_unavailable"));
      json_object_object_add(result, "message", json_object_new_string(guard == 1 ?
        "Project guidance changed or a more specific scope was discovered. Review the refreshed context before proposing the operation again." : guard == 3 ?
        "The tool registration or plugin pipeline changed. Review the current catalog before proposing the operation again." : e->text));
      json_object_object_add(result, "execution_started", json_object_new_boolean(false));
      json_object_object_add(result, "operation", json_object_new_string(la_string(row, "operation")));
      if (instruction_hash[0]) json_object_object_add(result, "instructions_sha256", json_object_new_string(instruction_hash));
      json_object_object_add(message, "role", json_object_new_string("tool"));
      json_object_object_add(message, "tool_call_id", json_object_new_string(call_id));
      json_object_object_add(message, "content", json_object_new_string(json_object_to_json_string_ext(result, JSON_C_TO_STRING_PLAIN)));
      if (la_effect_reject_prepared(r->store, la_string(row, "operation"), la_string(row, "run"), result, message, e) ||
          emit(r, "tool.preflight_rejected", result, e)) rc = 1;
      json_object_put(result); json_object_put(message); json_object_put(intent);
      if (rc) break;
      continue;
    }
    if (la_registry_root_validate(&r->registry, name, args, &effect, e)) { json_object_put(intent); rc = 1; break; }
    bool allowed = effect == LA_EFFECT_READ || (effect == LA_EFFECT_COMMAND ? r->options->allow_command : r->options->allow_write);
    if (!allowed) {
      if (set_state(r, "waiting_approval", e)) { json_object_put(intent); rc = 1; break; }
      la_fail(e, "Tool requires approval: %s", name);
      rc = emit(r, "tool.needs_approval", intent, e) ? 1 : 3;
      json_object_put(intent); break;
    }
    if (!tick(r)) { json_object_put(intent); rc = 130; break; }
    if (!la_registry_ready(&r->registry)) {
      la_fail(e, "Tool catalog changed before dispatch; continue explicitly to refresh its preparation");
      json_object_put(intent); rc = 1; break;
    }
    if (la_store_capacity(r->store, strlen(raw)+65536, 0, e)) {
      r->storage_refused = r->store->storage_blocked;
      json_object_put(intent); rc = r->storage_refused ? 3 : 1; break;
    }
    if (strcmp(name, "read_artifact") && la_artifact_admit(r->store, e)) {
      r->storage_refused = true;
      if (set_state(r, "waiting_storage", e) || emit(r, "tool.storage_blocked", intent, e)) rc = 1;
      else rc = 3;
      json_object_put(intent); break;
    }
    const char *operation = la_string(row, "operation");
    if (la_effect_dispatch(r->store, operation, e) || emit(r, "tool.started", intent, e)) {
      json_object_put(intent); rc = 1; break;
    }
    sdk_tree tree = {.run = r, .effect_run = la_string(row, "run"), .instructions = instruction_hash,
      .deadline = la_monotonic_ms()+la_registry_timeout(&r->registry, name)};
    sdk_scope scope = {.tree = &tree, .parent = operation, .caller = name};
    la_tool_context ctx = {.workspace = r->options->workspace, .tick = sdk_tick, .tick_context = &tree, .store = r->store,
      .sdk_dispatch = sdk_dispatch, .sdk_context = &scope, .deadline_ms = tree.deadline};
    sdk_scope *previous_scope = r->active_scope; r->active_scope = &scope;
    json_object *result = la_registry_execute(&r->registry, &ctx, name, args, e);
    r->active_scope = previous_scope;
    if (!result) {
      result = json_object_new_object();
      json_object_object_add(result, "error", json_object_new_string(e->text));
    }
    if (tree.unknown) json_object_object_add(result, "outcome_unknown", json_object_new_boolean(true));
    if (tree.refused) {
      json_object_object_add(result, "sdk_refused", json_object_new_boolean(true));
      json_object_object_add(result, "error", json_object_new_string(tree.refusal));
    }
    json_object *uncertain = object_field(result, "outcome_unknown");
    if (uncertain && json_object_get_boolean(uncertain)) {
      la_effect_recover(r->store, e); emit(r, "tool.outcome_unknown", result, e);
      json_object_put(result); json_object_put(intent); rc = 3; break;
    }
    json_object *artifact = NULL;
    json_object *saved = !strcmp(name, "read_artifact") ? json_object_get(result) :
      la_artifact_externalize(r->store, result, &artifact, e);
    if (!saved) {
      json_object *unknown = json_object_new_object();
      json_object_object_add(unknown, "outcome_unknown", json_object_new_boolean(true));
      json_object_object_add(unknown, "operation", json_object_new_string(operation));
      json_object_object_add(unknown, "error", json_object_new_string(e->text));
      json_object_object_add(unknown, "phase", json_object_new_string("artifact_persistence"));
      rc = la_effect_recover(r->store, e) || emit(r, "tool.outcome_unknown", unknown, e) ? 1 : 3;
      json_object_put(unknown); json_object_put(result); json_object_put(intent); json_object_put(artifact); break;
    }
    json_object *message = json_object_new_object();
    json_object_object_add(message, "role", json_object_new_string("tool"));
    json_object_object_add(message, "tool_call_id", json_object_new_string(call_id));
    json_object_object_add(message, "content", json_object_new_string(json_object_to_json_string_ext(saved, JSON_C_TO_STRING_PLAIN)));
    if (la_effect_result_artifact(r->store, operation, la_string(row, "run"), saved, message, artifact, e)) {
      json_object *unknown = json_object_new_object();
      json_object_object_add(unknown, "outcome_unknown", json_object_new_boolean(true));
      json_object_object_add(unknown, "operation", json_object_new_string(operation));
      json_object_object_add(unknown, "error", json_object_new_string(e->text));
      json_object_object_add(unknown, "phase", json_object_new_string("result_commit"));
      if (artifact) json_object_object_add(unknown, "artifact", json_object_get(artifact));
      rc = la_effect_recover(r->store, e) || emit(r, "tool.outcome_unknown", unknown, e) ? 1 : 3;
      json_object_put(unknown);
    } else if (emit(r, "tool.finished", saved, e) || after_tool(r, operation, la_string(row, "run"), name, saved, sdk_tick, &tree, e)) rc = 1;
    json_object_put(message); json_object_put(saved); json_object_put(artifact); json_object_put(result); json_object_put(intent);
    if (!rc && (tree.refused || !la_extensions_ready(r->options->extensions) || !la_mcp_registry_alive(r->options->mcp) ||
        !la_codemode_ready(r->options->codemode))) rc = 1;
    if (rc) break;
    if (!tick(r)) { rc = 130; break; }
  }
  json_object_put(a);
  if (!rc && la_store_tool_views_flush(r->store, r->run, e)) rc = 1;
  return rc;
}

static json_object *prepare_turn(run_context *r, json_object *message, la_error *e) {
  const char *role = la_string(message, "role");
  if (!role || strcmp(role, "assistant")) { la_fail(e, "Backend turn has no assistant message"); return NULL; }
  json_object *calls = object_field(message, "tool_calls");
  json_object *intents = json_object_new_array();
  for (size_t i = 0; calls && i < json_object_array_length(calls); ++i) {
    json_object *call = json_object_array_get_idx(calls, i), *fn = object_field(call, "function");
    const char *raw = la_string(fn, "arguments");
    json_object *args = raw ? la_json(raw, strlen(raw), e) : NULL;
    const char *name = la_string(fn, "name"), *call_id = la_string(call, "id");
    la_effect_class effect;
    int rc = args && call_id ? la_registry_root_validate(&r->registry, name, args, &effect, e) : -1;
    if (rc) { json_object_put(args); json_object_put(intents); return NULL; }
    json_object *proposal = json_object_new_object();
    json_object_object_add(proposal, "name", json_object_new_string(name));
    json_object_object_add(proposal, "arguments", args);
    json_object *intent = la_extensions_before_tool(r->options->extensions, r->store, r->run, proposal, tick, r, e);
    if (!intent) { json_object_put(proposal); json_object_put(intents); return NULL; }
    if (la_codemode_root_only(r->options->codemode) &&
        la_registry_root_validate(&r->registry, la_string(intent,"name"), object_field(intent,"arguments"), &effect, e)) {
      json_object_put(proposal); json_object_put(intent); json_object_put(intents); return NULL;
    }
    /* The original proposal remains in the atomically stored assistant turn;
     * avoid duplicating multi-megabyte argument strings in every intent. */
    json_object_put(proposal);
    json_object_object_add(intent, "call_id", json_object_new_string(call_id));
    if (r->options->extensions || r->options->mcp || r->options->codemode) {
      json_object *identity = la_registry_identity(&r->registry, la_string(intent, "name"), e);
      if (!identity) { json_object_put(intent); json_object_put(intents); return NULL; }
      json_object_object_add(intent, "registration", identity);
    }
    json_object_array_add(intents, intent);
  }
  return intents;
}

static int record_prompt(run_context *r, la_error *e) {
  if (!r->options->prompt) return 0;
  if (strlen(r->options->prompt) > 256u * 1024u) { la_fail(e, "Prompt exceeds 256 KiB"); return -1; }
  json_object *o = json_object_new_object();
  json_object_object_add(o, "role", json_object_new_string("user"));
  json_object_object_add(o, "content", json_object_new_string(r->options->prompt));
  int rc = la_store_event(r->store, "message", r->run, o, e);
  json_object_put(o); return rc;
}

/* One admission/loan/cancel/retirement path for ordinary and summary requests.
 * Summary calls consume the same per-run request and token budgets. */
static int model_request(run_context *r, lie_agent_backend_ops *backend, uint64_t *counter,
                           json_object *request, const char *purpose, const char *instructions,
                           json_object **turn, la_error *e) {
  *turn = NULL;
  if (r->requests >= r->options->max_turns) { la_fail(e, "Model request budget exhausted"); return 1; }
  la_run_options limits = *r->options;
  limits.max_tokens = (unsigned)json_object_get_int64(object_field(request, "max_tokens"));
  json_object *budget = la_context_budget(request, &limits, r->reserved_tokens, e);
  if (!budget) return 1;
  json_object_object_add(budget, "instructions_sha256", json_object_new_string(instructions));
  json_object_object_add(budget, "purpose", json_object_new_string(purpose));
  bool admitted = json_object_get_boolean(object_field(budget, "admitted"));
  uint64_t reservation = json_object_get_uint64(object_field(budget, "reservation_tokens"));
  int rc = emit(r, "context.budget", budget, e) ? 1 : 0; json_object_put(budget);
  if (rc) return rc;
  if (!admitted) {
    r->context_refused = true;
    la_fail(e, "Context or run token reservation exceeds the declared budget; compact history or use a qualified larger profile"); return 3;
  }
  if (!tick(r)) return 130;
  /* Reserve bounded journal room before starting a model response. Stream
   * events still pass through the same enforced SQLite cap as final records. */
  if (la_store_capacity(r->store, LA_STORAGE_MODEL_PAYLOAD, 0, e)) {
    r->storage_refused = r->store->storage_blocked; return r->storage_refused ? 3 : 1;
  }
  json_object *storage = la_storage_budget(r->store, e);
  if (!storage || emit(r, "storage.budget", storage, e)) { json_object_put(storage); return 1; }
  json_object_put(storage);
  if (*counter == UINT64_MAX) { la_fail(e, "Backend operation identity exhausted"); return 1; }
  const char *wire = json_object_to_json_string_ext(request, JSON_C_TO_STRING_PLAIN);
  uint64_t operation = ++*counter;
  if (backend->admit(backend->context, operation, wire, strlen(wire))) { la_fail(e, "Backend refused the request"); return 1; }
  ++r->requests; r->reserved_tokens += reservation; r->context_refused = false;
  bool retired = false, failed = false, cancel_sent = false;
  while (!retired) {
    if (!tick(r) && !cancel_sent) { backend->cancel(backend->context, operation); cancel_sent = true; }
    if (backend->progress(backend->context, 20)) { failed = true; backend->cancel(backend->context, operation); }
    lie_agent_backend_event event; int n = backend->next(backend->context, &event);
    if (n < 0) { failed = true; backend->cancel(backend->context, operation); continue; }
    if (!n) continue;
    json_object *data = la_json(event.json, event.json_bytes, e);
    if (!data || event.operation != operation) { failed = true; backend->cancel(backend->context, operation); }
    else {
      const char *kind = NULL;
      switch (event.kind) {
      case LIE_AGENT_EVENT_TEXT: if (!strcmp(purpose, "agent")) kind = la_extensions_has_hook(r->options->extensions, "after_request") ? "model.output.delta" : "output.delta"; break;
      case LIE_AGENT_EVENT_REASONING: if (!strcmp(purpose, "agent")) kind = la_extensions_has_hook(r->options->extensions, "after_request") ? "model.reasoning.delta" : "reasoning.delta"; break;
      case LIE_AGENT_EVENT_USAGE:
        kind = "usage.observed";
        json_object_object_add(data, "count_provenance", json_object_new_string(r->options->backend_name &&
          (!strcmp(r->options->backend_name, "native") || !strcmp(r->options->backend_name, "native-fixture")) ?
          !strcmp(r->options->backend_name, "native-fixture") ? "synthetic_core_observation" : "lie_core_observation" : "remote_provider_report"));
        break;
      case LIE_AGENT_EVENT_TOOL_DELTA: if (!strcmp(purpose, "agent")) kind = la_extensions_has_hook(r->options->extensions, "after_request") ? "model.tool.provisional" : "tool.provisional"; break;
      case LIE_AGENT_EVENT_TURN:
        if (*turn) { failed = true; la_fail(e, "Backend emitted more than one complete turn"); }
        else *turn = json_object_get(data);
        break;
      case LIE_AGENT_EVENT_ERROR:
        la_fail(e, "%s", la_string(data, "message") ? la_string(data, "message") : "Backend request failed");
        failed = true; kind = "backend.error"; break;
      case LIE_AGENT_EVENT_RETIRED: retired = true; kind = "backend.closed"; break;
      default: failed = true; la_fail(e, "Unknown backend event"); break;
      }
      if (kind) {
        /* Provisional HTTP tool fragments are an array; preserve that event
         * contract. Usage/retirement and text events are JSON objects. */
        if (json_object_is_type(data, json_type_object))
          json_object_object_add(data, "purpose", json_object_new_string(purpose));
        if (emit(r, kind, data, e)) { failed = true; backend->cancel(backend->context, operation); }
      }
    }
    json_object_put(data); backend->release(backend->context, &event);
  }
  if (r->cancelled) rc = 130;
  else if (failed || !*turn) { if (!e->text[0]) la_fail(e, "Backend did not produce a valid retired turn"); rc = 1; }
  if (!rc && la_extensions_has_hook(r->options->extensions, "after_request")) {
    if (la_store_event(r->store, "model.response", r->run, *turn, e)) rc = 1;
    json_object *projection = !rc ? la_extensions_hook(r->options->extensions, r->store, r->run, "after_request", *turn, tick, r, e) : NULL;
    if (!projection) rc = 1;
    else {
      json_object_put(*turn); *turn = projection;
      if (!strcmp(purpose, "agent")) {
        json_object *m = object_field(*turn, "message");
        const char *fields[] = {"reasoning_content", "content"}, *events[] = {"reasoning.delta", "output.delta"};
        for (size_t i = 0; i < 2; ++i) {
          const char *text = la_string(m, fields[i]); if (!text || !*text) continue;
          json_object *data = json_object_new_object(); json_object_object_add(data, "text", json_object_new_string(text));
          json_object_object_add(data, "purpose", json_object_new_string(purpose));
          if (emit(r, events[i], data, e)) rc = 1;
          json_object_put(data);
        }
      }
    }
  }
  if (rc) { json_object_put(*turn); *turn = NULL; }
  return rc;
}

typedef struct {
  run_context *run;
  lie_agent_backend_ops *backend;
  uint64_t *counter;
  const char *instructions;
} compact_context;
static int summarize(void *opaque, json_object *request, json_object **turn, la_error *e) {
  compact_context *c = opaque;
  int projected = project_request(c->run, request, "compaction", e);
  if (projected) return projected == 3 ? 3 : 1;
  return model_request(c->run, c->backend, c->counter, request, "compaction", c->instructions, turn, e);
}
static int compact_now(run_context *r, lie_agent_backend_ops *backend, uint64_t *counter,
                         json_object *instructions, la_error *e) {
  json_object *info = json_object_new_object();
  json_object_object_add(info, "automatic", json_object_new_boolean(!r->options->compact_only));
  int rc = emit(r, "context.compaction.started", info, e) ? 1 : 0; json_object_put(info);
  if (rc) return rc;
  compact_context c = {r, backend, counter, la_string(instructions, "sha256")};
  json_object *projection = NULL;
  rc = la_compact(r->store, r->options, r->run, instructions, summarize, &c, tick, r, &projection, e);
  if (!rc && emit(r, "context.compaction.finished", projection, e)) rc = 1;
  json_object_put(projection);
  if (rc == 3) r->context_refused = true;
  return rc;
}

int la_run(la_store *store, const la_run_options *options, la_error *e) {
#if LIE_AGENT_NATIVE
  if (!options->backend) { la_fail(e, "NATIVE build requires a session-owned LIE backend"); return 1; }
#endif
  if (options->backend) {
    const lie_agent_backend_ops *b = options->backend;
    if (b->abi_version != LIE_AGENT_BACKEND_ABI || b->struct_size < sizeof(*b) ||
        !b->capabilities || !b->admit || !b->progress || !b->next || !b->release || !b->cancel || !b->close ||
        !options->backend_name || !options->operation_counter) {
      la_fail(e, "Invalid session-owned backend contract"); return 1;
    }
  }
  run_context r = {.store = store, .options = options,
    .registry = {.extensions = options->extensions, .mcp = options->mcp, .codemode = options->codemode}};
  store->storage_blocked = false;
  if (options->owner_nonce) {
    if (!la_valid_id(options->owner_nonce)) { la_fail(e, "Invalid process incarnation"); return 1; }
    strcpy(r.nonce, options->owner_nonce);
  } else if (la_id(r.nonce, e)) return 1;
  if (la_id(r.run, e) || la_effect_recover(store, e) || set_state(&r, "running", e)) return 1;
  la_extensions_callbacks(options->extensions, invoke_callback, &r);
  la_extensions_validator(options->extensions, la_registry_validate, &r.registry);
  int rc = 0;
  if (la_artifact_verify_all(store, tick, &r, e)) {
    r.storage_refused = !r.cancelled; rc = r.cancelled ? 130 : 3; goto done;
  }
  if (la_storage_refresh(store, e)) { r.storage_refused = true; rc = 3; goto done; }
  rc = registry_sync(&r, true, e); if (rc) goto done;
  if (la_extensions_start(options->extensions, store, r.run, r.nonce, tick, &r, e)) { rc = 1; goto done; }
  if (options->mcp) {
    json_object *report = la_mcp_registry_report(options->mcp, e);
    if (!report || emit(&r, "mcp.catalog", report, e)) rc = 1;
    json_object_put(report);
    if (rc) goto done;
  }
  if (options->compact_only) {
    json_object *a = la_effect_pending(store, e);
    if (!a) rc = 1;
    else if (json_object_array_length(a)) { la_fail(e, "Complete or reconcile pending tool calls before compaction"); rc = 3; }
    json_object_put(a);
    if (!rc && la_store_tool_views_flush(store, r.run, e)) rc = 1;
  } else rc = pending(&r, e);
  if (rc) goto done;
  if (options->mcp_context_file || options->mcp_context_selection) {
    json_object *selection = options->mcp_context_selection ? json_object_get(options->mcp_context_selection) : la_mcp_context_read(options->mcp_context_file, e);
    int imported = selection ? la_mcp_context_import(store, options->mcp, selection, tick, &r, options->jsonl, e) : -1;
    json_object_put(selection);
    if (imported) { rc = r.cancelled ? 130 : 1; goto done; }
  }
  if (record_prompt(&r, e)) { rc = 1; goto done; }
  r.plugin_prompt = la_extensions_contributions(options->extensions, store, r.run, "prompt", tick, &r, e);
  if (!r.plugin_prompt) { rc = 1; goto done; }
  json_object *info = json_object_new_object();
  json_object_object_add(info, "backend", json_object_new_string(options->backend ? options->backend_name : "http"));
  json_object_object_add(info, "model", json_object_new_string(options->model));
  json_object_object_add(info, "native_inference", json_object_new_boolean(options->backend && options->native_inference));
  if (emit(&r, "run.started", info, e)) rc = 1;
  json_object_put(info);
  if (rc) goto done;
  if (session_event(&r, "run.started", 0, e)) { rc = 1; goto done; }
  lie_agent_backend_ops backend;
  bool own_backend = options->backend == NULL;
  if (own_backend) {
#if !LIE_AGENT_NATIVE
    const char *key = options->api_key ? options->api_key :
      (options->api_key_env && *options->api_key_env ? getenv(options->api_key_env) : NULL);
    if (options->discovery && !options->discovery->credential_authorized) key = NULL;
    int opened = options->discovery ?
      la_http_backend_selected(&backend, options->endpoint, key, e) :
      la_http_backend(&backend, options->endpoint, key, e);
    if (opened) { rc = 1; goto done; }
#endif
  } else backend = *options->backend;
  uint64_t local_counter = 0;
  uint64_t *counter = options->operation_counter ? options->operation_counter : &local_counter;
  if (options->compact_only) {
    json_object *instructions = la_context_instructions(store, options, e);
    rc = instructions ? compact_now(&r, &backend, counter, instructions, e) : 1;
    json_object_put(instructions);
  }
  bool compacted_for_request = false;
  while (!rc && !options->compact_only) {
    rc = registry_sync(&r, true, e); if (rc) break;
    json_object *instructions = la_context_instructions(store, options, e);
    if (!instructions) { rc = 1; break; }
    char instruction_hash[65]; strcpy(instruction_hash, la_string(instructions, "sha256"));
    json_object *history = NULL;
    int history_rc = la_compact_history(store, tick, &r, &history, e);
    if (history_rc == 2 && options->auto_compact) {
      rc = compact_now(&r, &backend, counter, instructions, e);
      json_object_put(instructions);
      if (!rc) continue;
      break;
    }
    if (history_rc) {
      json_object_put(instructions);
      rc = history_rc == 2 ? 3 : history_rc == 130 ? 130 : 1;
      if (rc == 3) r.context_refused = true;
      break;
    }
    json_object *catalog = la_registry_root_catalog(&r.registry, e);
    if (!catalog || !json_object_array_length(history)) {
      json_object_put(history); json_object_put(catalog); json_object_put(instructions);
      la_fail(e, "A nonempty conversation and valid tool catalog are required"); rc = 1; break;
    }
    json_object *messages = la_context_messages(history, instructions, e); json_object_put(history);
    if (!messages) { json_object_put(catalog); json_object_put(instructions); rc = 1; break; }
    json_object *request = json_object_new_object();
    json_object_object_add(request, "model", json_object_new_string(options->model));
    json_object_object_add(request, "messages", messages); json_object_object_add(request, "tools", catalog);
    json_object_object_add(request, "stream", json_object_new_boolean(true));
    json_object *stream_options = json_object_new_object();
    json_object_object_add(stream_options, "include_usage", json_object_new_boolean(true));
    json_object_object_add(request, "stream_options", stream_options);
    json_object_object_add(request, "parallel_tool_calls", json_object_new_boolean(false));
    json_object_object_add(request, "max_tokens", json_object_new_int((int)options->max_tokens));
    int projected = project_request(&r, request, "agent", e);
    if (projected) {
      json_object_put(request);
      if (projected == 3 && options->auto_compact && !compacted_for_request) {
        compacted_for_request = true;
        rc = compact_now(&r, &backend, counter, instructions, e);
        json_object_put(instructions);
        if (!rc) continue;
      } else { json_object_put(instructions); rc = projected == 3 ? 3 : 1; }
      break;
    }
    json_object *budget = la_context_budget(request, options, r.reserved_tokens, e);
    bool exceeds_context = budget && json_object_get_uint64(object_field(budget, "reservation_tokens")) > la_context_limit(options);
    json_object_put(budget);
    if (exceeds_context && options->auto_compact && !compacted_for_request) {
      compacted_for_request = true;
      json_object_put(request);
      rc = compact_now(&r, &backend, counter, instructions, e);
      json_object_put(instructions);
      if (!rc) continue;
      break;
    }
    json_object_put(instructions);
    json_object *turn = NULL;
    char catalog_generation[65] = "";
    const char *generation = la_mcp_registry_generation(options->mcp);
    if (generation) snprintf(catalog_generation, sizeof(catalog_generation), "%s", generation);
    rc = model_request(&r, &backend, counter, request, "agent", instruction_hash, &turn, e);
    if (!rc) compacted_for_request = false;
    json_object_put(request);
    json_object *message = object_field(turn, "message");
    if (!rc) rc = registry_sync(&r, false, e);
    generation = la_mcp_registry_generation(options->mcp);
    if (!rc && generation && strcmp(catalog_generation, generation)) {
      json_object *superseded = json_object_new_object();
      json_object_object_add(superseded, "previous_generation", json_object_new_string(catalog_generation));
      json_object_object_add(superseded, "generation", json_object_new_string(generation));
      json_object_object_add(superseded, "message", json_object_get(message));
      json_object_object_add(superseded, "execution_started", json_object_new_boolean(false));
      if (emit(&r, "mcp.response_superseded", superseded, e)) rc = 1;
      json_object_put(superseded); json_object_put(turn); continue;
    }
    json_object *intents = !rc ? prepare_turn(&r, message, e) : NULL;
    if (!rc && !intents) rc = 1;
    if (!rc && la_store_turn_registered(store, r.run, message, instruction_hash, intents, e)) rc = 1;
    json_object_put(intents);
    bool has_tools = object_field(message, "tool_calls") != NULL;
    json_object_put(turn);
    if (rc || !has_tools) break;
    rc = pending(&r, e);
  }
  if (own_backend && backend.close(backend.context)) { la_fail(e, "Backend still owns live resources"); rc = 1; }
done:
  la_extensions_callbacks(options->extensions, NULL, NULL);
  la_extensions_validator(options->extensions, NULL, NULL);
  if (r.callback_unknown) {
    json_object *unknown = json_object_new_object();
    json_object_object_add(unknown, "operation", json_object_new_string(r.unknown_callback));
    json_object_object_add(unknown, "outcome_unknown", json_object_new_boolean(true));
    rc = la_effect_recover(store, e) || emit(&r, "extension.outcome_unknown", unknown, e) ? 1 : 3;
    json_object_put(unknown);
  }
  if (!rc && la_store_tool_views_flush(store, r.run, e)) rc = 1;
  if (store->storage_blocked && rc == 1) { r.storage_refused = true; rc = 3; }
  if (r.plugin_prompt && la_extensions_ready(options->extensions)) {
    la_error notification = {{0}};
    if (session_event(&r, "run.finishing", rc, &notification) && !rc) { rc = 1; la_fail(e, "%s", notification.text); }
  }
  json_object_put(r.plugin_prompt);
  if (store->storage_blocked && rc == 1) { r.storage_refused = true; rc = 3; }
  if (!options->jsonl) fputc('\n', stdout);
  json_object *finished = json_object_new_object();
  json_object_object_add(finished, "status", json_object_new_string(rc == 0 ? "completed" : rc == 3 ? r.storage_refused ? "needs_storage" : r.context_refused ? "needs_context" : "needs_approval_or_reconciliation" : rc == 130 ? "cancelled" : "failed"));
  json_object_object_add(finished, "token_reservations", json_object_new_uint64(r.reserved_tokens));
  json_object_object_add(finished, "model_requests", json_object_new_int64(r.requests));
  json_object_object_add(finished, "exit_code", json_object_new_int(rc));
  if (rc && e->text[0]) json_object_object_add(finished, "message", json_object_new_string(e->text));
  if (emit(&r, "run.finished", finished, e)) rc = 1;
  json_object_put(finished);
  if (set_state(&r, rc == 1 ? "failed" : r.storage_refused ? "waiting_storage" : r.context_refused ? "waiting_context" : "stopped", e)) rc = 1;
  return rc;
}
