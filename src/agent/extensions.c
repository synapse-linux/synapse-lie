/* SPDX-License-Identifier: MIT */
#include "extensions.h"
#include "schema.h"
#include <errno.h>
#include <fcntl.h>
#include <openssl/evp.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define PLUGINS 8u
#define TOOLS (PLUGINS * 32u)
typedef struct { la_runner *runner; json_object *descriptor; } instance;
typedef struct {
  char name[64]; const char *local, *origin, *version;
  json_object *schema, *identity;
  la_effect_class effect;
  unsigned instance;
} registration;
struct la_extensions {
  instance instances[PLUGINS]; registration tools[TOOLS];
  unsigned count, registered, timeout;
  bool ready, close_failed, started, stopping;
  la_store *store;
  char last_run[LA_ID_BYTES];
  la_error close_error;
  json_object *profile, *pipeline;
  la_extension_invoke invoke;
  void *invoke_context;
  la_extension_validate validate;
  void *validate_context;
};
void la_extensions_validator(la_extensions *x, la_extension_validate validate, void *context) {
  if (x) { x->validate = validate; x->validate_context = context; }
}
void la_extensions_callbacks(la_extensions *x, la_extension_invoke invoke, void *context) {
  if (x) { x->invoke = invoke; x->invoke_context = context; }
}
static json_object *get(json_object *o, const char *key) { json_object *v = NULL; json_object_object_get_ex(o, key, &v); return v; }
static bool exact(json_object *o, const char *const keys[], size_t count) {
  if (!json_object_is_type(o, json_type_object) || json_object_object_length(o) != (int)count) return false;
  for (size_t i = 0; i < count; ++i) { json_object *v; if (!json_object_object_get_ex(o, keys[i], &v)) return false; }
  return true;
}
static bool id(const char *s, size_t limit, bool underscore) {
  if (!s || !*s || strlen(s) > limit || s[0] < 'a' || s[0] > 'z') return false;
  for (; *s; ++s) if (!(*s >= 'a' && *s <= 'z') && !(*s >= '0' && *s <= '9') && (underscore ? *s != '_' : *s != '-')) return false;
  return true;
}
static bool version_ok(const char *s) {
  if (!s || !*s || strlen(s) > 128) return false;
  for (unsigned group = 0; group < 3; ++group) {
    if (*s < '0' || *s > '9') return false;
    while (*s >= '0' && *s <= '9') ++s;
    if (group < 2) { if (*s++ != '.') return false; }
  }
  if (!*s) return true;
  if (*s++ != '-' || !*s) return false;
  for (; *s; ++s) if (!(*s >= 'a' && *s <= 'z') && !(*s >= '0' && *s <= '9') && *s != '-' && *s != '.') return false;
  return true;
}
static bool hash(const void *data, size_t bytes, char hex[65], la_error *e) {
  unsigned char digest[32]; unsigned length;
  if (!EVP_Digest(data, bytes, digest, &length, EVP_sha256(), NULL) || length != 32) { la_fail(e, "Cannot hash extension identity"); return false; }
  for (unsigned i = 0; i < 32; ++i) snprintf(hex+2*i, 3, "%02x", digest[i]);
  return true;
}
static bool json_hash(json_object *o, char hex[65], la_error *e) {
  size_t n; const char *wire = json_object_to_json_string_length(o, JSON_C_TO_STRING_PLAIN, &n);
  return wire && hash(wire, n, hex, e);
}
static json_object *copy_json(json_object *o, la_error *e) {
  json_object *copy = NULL;
  if (json_object_deep_copy(o, &copy, NULL)) { la_fail(e, "Cannot copy extension contract"); return NULL; }
  return copy;
}
static json_object *read_json(const char *path, size_t limit, char sha[65], la_error *e) {
  if (!path || path[0] != '/' || strlen(path) >= LA_PATH_LIMIT) { la_fail(e, "Use an absolute extension file path"); return NULL; }
  int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
  struct stat st;
  if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 0 || (uint64_t)st.st_size > limit) {
    if (fd >= 0) close(fd);
    la_fail(e, "Extension configuration must be a bounded regular non-symlink file"); return NULL;
  }
  char *bytes = malloc(limit+1); if (!bytes) { close(fd); la_fail(e, "Cannot allocate extension configuration"); return NULL; }
  size_t used = 0; bool failed = false;
  while (used <= limit) {
    ssize_t n = read(fd, bytes+used, limit+1-used);
    if (n < 0 && errno == EINTR) continue;
    if (n < 0) { failed = true; break; }
    if (!n) break;
    used += (size_t)n;
  }
  close(fd);
  json_object *value = !failed && used <= limit && hash(bytes, used, sha, e) ? la_json(bytes, used, e) : NULL;
  free(bytes); if (!value && !*e->text) la_fail(e, "Cannot read extension configuration"); return value;
}
static bool entry_identity(const char *manifest, const char *entry, char sha[65], la_error *e) {
  if (!entry || strlen(entry) >= LA_PATH_LIMIT || strlen(manifest) >= LA_PATH_LIMIT) return false;
  size_t length = strlen(entry);
  if (length < 4 || (strcmp(entry+length-3, ".js") && (length < 5 || strcmp(entry+length-4, ".mjs")))) return false;
  char directory[LA_PATH_LIMIT], root[LA_PATH_LIMIT], joined[LA_PATH_LIMIT], canonical[LA_PATH_LIMIT];
  strcpy(directory, manifest); char *slash = strrchr(directory, '/'); if (!slash) return false;
  if (slash == directory) slash[1] = 0; else *slash = 0;
  if (!realpath(directory, root) || la_join(joined, root, entry, e) || !realpath(joined, canonical)) return false;
  size_t n = strlen(root);
  if (strncmp(root, canonical, n) || (n > 1 && canonical[n] != '/')) return false;
  int fd = open(canonical, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK); struct stat info;
  if (fd < 0 || fstat(fd, &info) || !S_ISREG(info.st_mode) || info.st_size < 0 || info.st_size > 1024*1024) {
    if (fd >= 0) close(fd);
    return false;
  }
  size_t limit = 1024*1024; char *bytes = malloc(limit+1); size_t used = 0; bool ok = bytes != NULL;
  while (ok && used <= limit) {
    ssize_t got = read(fd, bytes+used, limit+1-used);
    if (got < 0 && errno == EINTR) continue;
    if (got < 0) { ok = false; break; }
    if (!got) break;
    used += (size_t)got;
  }
  close(fd); ok = ok && used <= limit && hash(bytes, used, sha, e); free(bytes); return ok;
}
static la_runner_retirement retire_fault(instance *p, la_tick tick, void *context) {
  la_runner_retirement receipt = {.exit_code = -1};
  if (la_runner_busy(p->runner)) return receipt; /* Owning callback must unwind first. */
  while (p->runner) {
    la_error ignored = {{0}};
    int status = la_runner_close(&p->runner, tick, context, &receipt, &ignored);
    if (status >= 0) break;
    struct pollfd unused = {-1, 0, 0}; (void)poll(&unused, 0, 20);
  }
  return receipt;
}
static registration *find(la_extensions *x, const char *name) {
  if (x && name) for (unsigned i = 0; i < x->registered; ++i) if (!strcmp(x->tools[i].name, name)) return &x->tools[i];
  return NULL;
}
bool la_extensions_ready(const la_extensions *x) { return !x || x->ready; }
unsigned la_extensions_timeout(la_extensions *x, const char *name) { return find(x, name) ? x->timeout : 600000; }
int la_extensions_validate(la_extensions *x, const char *name, json_object *arguments, la_effect_class *effect, la_error *e) {
  if (x && !x->ready) { la_fail(e, "Extension instance is unavailable; start another invocation explicitly"); return -1; }
  registration *tool = find(x, name);
  if (tool) {
    if (!json_object_is_type(arguments, json_type_object) || la_schema_match(tool->schema, arguments, e)) return -1;
    *effect = tool->effect; return 0;
  }
  bool mutation;
  if (la_tool_validate(name, arguments, &mutation, e)) return -1;
  *effect = !mutation ? LA_EFFECT_READ : !strcmp(name, "run_command") ? LA_EFFECT_COMMAND : LA_EFFECT_WRITE;
  return 0;
}
json_object *la_extensions_identity(la_extensions *x, const char *name, la_error *e) {
  if (!x) return NULL;
  registration *tool = find(x, name);
  json_object *identity = tool ? copy_json(tool->identity, e) : json_object_new_object();
  if (!identity) return NULL;
  if (!tool) {
    json_object_object_add(identity, "origin", json_object_new_string("native"));
    json_object_object_add(identity, "name", json_object_new_string(name));
    json_object_object_add(identity, "version", json_object_new_string(LA_VERSION));
  }
  json_object_object_add(identity, "pipeline", json_object_get(x->pipeline)); return identity;
}
json_object *la_extensions_catalog(la_extensions *x, la_error *e) {
  if (x && !x->ready) { la_fail(e, "Extension pipeline is unavailable"); return NULL; }
  json_object *catalog = la_tool_catalog(e); if (!catalog || !x) return catalog;
  for (unsigned i = 0; i < x->registered; ++i) {
    registration *tool = &x->tools[i];
    json_object *item = json_object_new_object(), *fn = json_object_new_object();
    json_object_object_add(item, "type", json_object_new_string("function"));
    json_object_object_add(fn, "name", json_object_new_string(tool->name));
    json_object_object_add(fn, "description", json_object_get(get(tool->identity, "description")));
    json_object *schema = copy_json(tool->schema, e);
    if (!schema) { json_object_put(fn); json_object_put(item); json_object_put(catalog); return NULL; }
    json_object_object_add(fn, "parameters", schema); json_object_object_add(item, "function", fn); json_object_array_add(catalog, item);
  }
  return catalog;
}
static bool advertised(instance *p, const char *hook) {
  json_object *hooks = get(p->descriptor, "hooks");
  for (size_t i = 0; i < json_object_array_length(hooks); ++i)
    if (!strcmp(json_object_get_string(json_object_array_get_idx(hooks, i)), hook)) return true;
  return false;
}
bool la_extensions_has_hook(la_extensions *x, const char *hook) {
  if (x) for (unsigned i = 0; i < x->count; ++i) if (advertised(&x->instances[i], hook)) return true;
  return false;
}

/* The hook request profile is text-only and checks complete tool bundles.
 * Projection changes do not rewrite the authoritative conversation journal. */
static bool messages_valid(json_object *messages, bool allow_pending) {
  if (!json_object_is_type(messages, json_type_array) || !json_object_array_length(messages) || json_object_array_length(messages) > 4096) return false;
  const char *ids[64]; bool seen[64]; size_t count = 0, remaining = 0;
  for (size_t i = 0; i < json_object_array_length(messages); ++i) {
    json_object *m = json_object_array_get_idx(messages, i), *content = get(m, "content"), *calls = get(m, "tool_calls");
    const char *role = la_string(m, "role");
    if (!role || (!json_object_is_type(content, json_type_string) && content != NULL)) return false;
    bool assistant = !strcmp(role, "assistant"), tool = !strcmp(role, "tool");
    if (!assistant && !tool && strcmp(role, "system") && strcmp(role, "user")) return false;
    json_object_object_foreach(m, key, value) {
      (void)value;
      if (strcmp(key, "role") && strcmp(key, "content") &&
          (!assistant || (strcmp(key, "tool_calls") && strcmp(key, "reasoning_content"))) && (!tool || strcmp(key, "tool_call_id"))) return false;
    }
    if (tool) {
      const char *actual = la_string(m, "tool_call_id"); bool found = false;
      if (!actual || !remaining || !json_object_is_type(content, json_type_string)) return false;
      for (size_t j = 0; j < count; ++j) if (!strcmp(ids[j], actual) && !seen[j]) { seen[j] = true; --remaining; found = true; break; }
      if (!found) return false;
      continue;
    }
    if (remaining) return false;
    if (!assistant && !json_object_is_type(content, json_type_string)) return false;
    json_object *reasoning = get(m, "reasoning_content");
    if (reasoning && !json_object_is_type(reasoning, json_type_string)) return false;
    if (!calls) continue;
    if (!assistant || !json_object_is_type(calls, json_type_array) || !(count = json_object_array_length(calls)) || count > 64) return false;
    remaining = count; memset(seen, 0, sizeof(seen));
    for (size_t j = 0; j < count; ++j) {
      json_object *call = json_object_array_get_idx(calls, j), *fn = get(call, "function");
      const char *const call_keys[] = {"id", "type", "function"}, *const fn_keys[] = {"name", "arguments"};
      const char *type = la_string(call, "type"), *name = la_string(fn, "name"), *args = la_string(fn, "arguments");
      ids[j] = la_string(call, "id");
      if (!exact(call, call_keys, 3) || !exact(fn, fn_keys, 2) || !ids[j] || !*ids[j] || strlen(ids[j]) > 128 ||
          !type || strcmp(type, "function") || !name || !*name || strlen(name) > 128 || !args) return false;
      la_error ignored = {{0}}; json_object *parsed = la_json(args, strlen(args), &ignored);
      bool valid = json_object_is_type(parsed, json_type_object); json_object_put(parsed); if (!valid) return false;
      for (size_t k = 0; k < j; ++k) if (!strcmp(ids[k], ids[j])) return false;
    }
  }
  return allow_pending || !remaining;
}
static bool hook_value_valid(const char *hook, json_object *before, json_object *after) {
  if (!strcmp(hook, "before_request")) {
    const char *const keys[] = {"messages"}; return exact(after, keys, 1) && messages_valid(get(after, "messages"), false);
  }
  if (!strcmp(hook, "after_request")) {
    const char *const keys[] = {"message", "finish_reason"}; const char *reason = la_string(after, "finish_reason");
    json_object *m = get(after, "message"), *list = json_object_new_array();
    json_object_array_add(list, json_object_get(m));
    const char *role = la_string(m, "role");
    bool valid = exact(after, keys, 2) && role && !strcmp(role, "assistant") && messages_valid(list, true) && reason &&
      (!strcmp(reason, "stop") || !strcmp(reason, "length") || !strcmp(reason, "tool_calls")) &&
      (!strcmp(reason, "tool_calls") == (get(m, "tool_calls") != NULL));
    json_object_put(list); return valid;
  }
  if (!strcmp(hook, "after_tool")) {
    const char *const keys[] = {"name", "result"}; const char *a = la_string(before, "name"), *b = la_string(after, "name");
    return exact(after, keys, 2) && a && b && !strcmp(a, b);
  }
  return false;
}
static json_object *callback(la_extensions *x, unsigned which, la_store *s, const char *run,
                               const char *kind, const char *op, json_object *params, unsigned timeout,
                               la_tick tick, void *context, la_error *e) {
  if (!x->ready) { la_fail(e, "Extension callback pipeline is unavailable"); return NULL; }
  char id[LA_ID_BYTES]; if (la_id(id, e)) return NULL;
  instance *p = &x->instances[which]; json_object *audit = json_object_new_object();
  json_object_object_add(audit, "callback", json_object_new_string(kind));
  json_object_object_add(audit, "id", json_object_new_string(id));
  json_object_object_add(audit, "origin", json_object_get(get(p->descriptor, "id")));
  json_object_object_add(audit, "manifest_sha256", json_object_get(get(p->descriptor, "manifest_sha256")));
  json_object_object_add(audit, "entry_sha256", json_object_get(get(p->descriptor, "entry_sha256")));
  char input_hash[65];
  if (!json_hash(params, input_hash, e)) { json_object_put(audit); return NULL; }
  json_object_object_add(audit, "input_sha256", json_object_new_string(input_hash));
  if (!strcmp(op, "session")) json_object_object_add(audit, "event_type", json_object_get(get(params, "type")));
  if (la_store_event(s, "extension.callback.started", run, audit, e)) { json_object_put(audit); return NULL; }
  la_extension_callback call = {.runner = p->runner, .id = id, .origin = la_string(p->descriptor, "id"),
    .run = run, .kind = kind, .operation = op, .parameters = params, .identity = audit,
    .timeout_ms = timeout, .progress = tick, .progress_context = context};
  json_object *result = x->invoke && strcmp(op, "session") ? x->invoke(x->invoke_context, &call, e) :
    la_runner_call(p->runner, op, params, timeout, tick, context, NULL, NULL, e);
  if (!result) {
    x->ready = false; la_runner_retirement retired = retire_fault(p, tick, context);
    json_object_object_add(audit, "runner_retired", json_object_new_boolean(retired.exited));
    json_object_object_add(audit, "runner_pid", json_object_new_int(retired.pid));
    json_object_object_add(audit, "runner_exit_code", json_object_new_int(retired.exit_code));
    json_object_object_add(audit, "error", json_object_new_string(e->text));
    la_error ignored = {{0}}; (void)la_store_event(s, "extension.callback.failed", run, audit, &ignored);
  } else {
    char digest[65];
    if (!json_hash(result, digest, e)) { json_object_put(result); result = NULL; }
    else json_object_object_add(audit, "response_sha256", json_object_new_string(digest));
    if (result && la_store_event(s, "extension.callback.returned", run, audit, e)) { json_object_put(result); result = NULL; }
  }
  if (!x->ready && !la_runner_busy(p->runner)) (void)retire_fault(p, tick, context);
  json_object_put(audit); return result;
}
bool la_extensions_hook_fits(la_extensions *x, const char *hook, json_object *value, size_t *bytes) {
  if (bytes) *bytes = 0;
  if (!la_extensions_has_hook(x, hook)) return true;
  json_object *params = json_object_new_object();
  json_object_object_add(params, "name", json_object_new_string(hook));
  json_object_object_add(params, "value", json_object_get(value));
  bool fits = la_runner_frame_fits("hook", params, bytes);
  json_object_put(params); return fits;
}
json_object *la_extensions_hook(la_extensions *x, la_store *s, const char *run, const char *hook,
                                 json_object *value, la_tick tick, void *context, la_error *e) {
  if (!x || !la_extensions_has_hook(x, hook)) return json_object_get(value);
  json_object *current = copy_json(value, e); if (!current) return NULL;
  for (unsigned i = 0; i < x->count; ++i) if (advertised(&x->instances[i], hook)) {
    json_object *params = json_object_new_object();
    json_object_object_add(params, "name", json_object_new_string(hook));
    json_object_object_add(params, "value", json_object_get(current));
    json_object *reply = callback(x, i, s, run, hook, "hook", params, x->timeout, tick, context, e); json_object_put(params);
    const char *const keys[] = {"value"};
    if (!reply || !exact(reply, keys, 1) || !hook_value_valid(hook, current, get(reply, "value"))) {
      if (reply) { la_fail(e, "Extension %s returned an invalid projection", hook); x->ready = false; (void)retire_fault(&x->instances[i], tick, context); }
      json_object_put(reply); json_object_put(current); return NULL;
    }
    json_object_put(current); current = json_object_get(get(reply, "value")); json_object_put(reply);
  }
  return current;
}
json_object *la_extensions_contributions(la_extensions *x, la_store *s, const char *run,
                                          const char *kind, la_tick tick, void *context, la_error *e) {
  json_object *items = json_object_new_array(); if (!x) return items;
  size_t bytes = 0;
  for (unsigned i = 0; i < x->count; ++i) {
    json_object *kinds = get(x->instances[i].descriptor, "contributions"); bool present = false;
    for (size_t j = 0; j < json_object_array_length(kinds); ++j) if (!strcmp(json_object_get_string(json_object_array_get_idx(kinds, j)), kind)) present = true;
    if (!present) continue;
    json_object *params = json_object_new_object(); json_object_object_add(params, "kind", json_object_new_string(kind));
    json_object *reply = callback(x, i, s, run, kind, "contribute", params, x->timeout, tick, context, e); json_object_put(params);
    bool returned = reply != NULL;
    const char *const keys[] = {"items"}; json_object *list = get(reply, "items");
    bool valid = exact(reply, keys, 1) && json_object_is_type(list, json_type_array) && json_object_array_length(list) <= 32;
    for (size_t j = 0; valid && j < json_object_array_length(list); ++j) {
      json_object *item = json_object_array_get_idx(list, j); const char *const fields[] = {"label", "text"};
      const char *label = la_string(item, "label"), *text = la_string(item, "text");
      valid = exact(item, fields, 2) && label && strlen(label) <= 128 && text && strlen(text) <= 32768 &&
        strlen(label)+strlen(text) <= 131072-bytes && json_object_array_length(items) < 64;
      if (!valid) break;
      bytes += strlen(label)+strlen(text);
      json_object *copy = copy_json(item, e); if (!copy) { valid = false; break; }
      json_object_object_add(copy, "origin", json_object_get(get(x->instances[i].descriptor, "id"))); json_object_array_add(items, copy);
    }
    json_object_put(reply);
    if (!valid) {
      if (returned || !*e->text) la_fail(e, "Extension contributions exceed their closed profile or aggregate bound");
      x->ready = false; (void)retire_fault(&x->instances[i], tick, context); json_object_put(items); return NULL;
    }
  }
  return items;
}
int la_extensions_session(la_extensions *x, la_store *s, const char *run, json_object *event,
                           la_tick tick, void *context, la_error *e) {
  if (!x) return 0;
  for (unsigned i = 0; i < x->count; ++i) if (json_object_get_boolean(get(x->instances[i].descriptor, "session_events"))) {
    unsigned timeout = x->stopping && x->timeout > 500 ? 500 : x->timeout;
    json_object *reply = callback(x, i, s, run, "session", "session", event, timeout, tick, context, e);
    const char *const keys[] = {"accepted"};
    bool valid = exact(reply, keys, 1) && json_object_is_type(get(reply, "accepted"), json_type_boolean) && json_object_get_boolean(get(reply, "accepted"));
    json_object_put(reply);
    if (!valid) {
      if (!*e->text) la_fail(e, "Extension session acknowledgment is invalid");
      x->ready = false; (void)retire_fault(&x->instances[i], tick, context); return -1;
    }
  }
  if (run) snprintf(x->last_run, sizeof(x->last_run), "%s", run);
  return 0;
}
int la_extensions_start(la_extensions *x, la_store *s, const char *run, const char *nonce,
                         la_tick tick, void *context, la_error *e) {
  if (!x || x->started) return 0;
  x->store = s;
  json_object *event = json_object_new_object();
  json_object_object_add(event, "type", json_object_new_string("session.started"));
  json_object_object_add(event, "session", json_object_new_string(s->id));
  json_object_object_add(event, "nonce", json_object_new_string(nonce));
  int rc = la_extensions_session(x, s, run, event, tick, context, e); json_object_put(event);
  if (!rc) x->started = true;
  return rc;
}
json_object *la_extensions_before_tool(la_extensions *x, la_store *s, const char *run,
                                        json_object *proposal, la_tick tick, void *context, la_error *e) {
  if (!x) return json_object_get(proposal);
  json_object *current = copy_json(proposal, e); if (!current) return NULL;
  for (unsigned i = 0; i < x->count; ++i) if (advertised(&x->instances[i], "before_tool")) {
    json_object *params = json_object_new_object();
    json_object_object_add(params, "name", json_object_new_string("before_tool"));
    json_object_object_add(params, "value", json_object_get(current));
    json_object *response = callback(x, i, s, run, "before_tool", "hook", params, x->timeout, tick, context, e);
    json_object_put(params);
    const char *const response_keys[] = {"value"}, *const proposal_keys[] = {"name", "arguments"};
    la_effect_class effect;
    if (!response || !exact(response, response_keys, 1) || !exact(get(response, "value"), proposal_keys, 2) ||
        (x->validate ? x->validate(x->validate_context, la_string(get(response, "value"), "name"), get(get(response, "value"), "arguments"), &effect, e) :
         la_extensions_validate(x, la_string(get(response, "value"), "name"), get(get(response, "value"), "arguments"), &effect, e))) {
      if (!*e->text) la_fail(e, "Plugin hook returned an invalid tool proposal");
      x->ready = false; (void)retire_fault(&x->instances[i], tick, context);
      json_object_put(response); json_object_put(current); return NULL;
    }
    json_object_put(current); current = json_object_get(get(response, "value")); json_object_put(response);
  }
  return current;
}
json_object *la_extensions_execute(la_extensions *x, const la_tool_context *context, const char *name, json_object *arguments, la_error *e) {
  registration *tool = find(x, name);
  if (!tool) return la_tool_execute(context, name, arguments, e);
  json_object *params = json_object_new_object();
  json_object_object_add(params, "name", json_object_new_string(tool->local));
  json_object_object_add(params, "arguments", json_object_get(arguments));
  unsigned timeout = x->timeout;
  if (context->deadline_ms) {
    int64_t remaining = context->deadline_ms-la_monotonic_ms();
    if (remaining < (int64_t)timeout) timeout = remaining > 0 ? (unsigned)remaining : 1;
  }
  json_object *response = la_runner_call(x->instances[tool->instance].runner, "tool", params, timeout,
    context->tick, context->tick_context, context->sdk_dispatch, context->sdk_context, e);
  json_object_put(params);
  const char *const keys[] = {"value"};
  if (!response || !exact(response, keys, 1)) {
    la_runner_phase phase = la_runner_last_phase(x->instances[tool->instance].runner);
    bool unknown = response || phase == LA_RUNNER_CALL_SENT;
    x->ready = false;
    la_runner_retirement retired = retire_fault(&x->instances[tool->instance], context->tick, context->tick_context);
    json_object_put(response); response = json_object_new_object();
    json_object_object_add(response, "outcome_unknown", json_object_new_boolean(unknown));
    json_object_object_add(response, "execution_started", phase == LA_RUNNER_CALL_SENT ? NULL : json_object_new_boolean(phase == LA_RUNNER_CALL_TERMINAL));
    json_object_object_add(response, "dispatch_sent", json_object_new_boolean(phase != LA_RUNNER_CALL_NOT_SENT));
    json_object_object_add(response, "terminal_result_observed", json_object_new_boolean(phase == LA_RUNNER_CALL_TERMINAL));
    json_object_object_add(response, "error", json_object_new_string(*e->text ? e->text : "Plugin returned an invalid result"));
    json_object_object_add(response, "runner_retired", json_object_new_boolean(retired.exited));
    json_object_object_add(response, "runner_exit_code", json_object_new_int(retired.exit_code));
  } else {
    json_object *flag = NULL;
    if (json_object_object_get_ex(get(response, "value"), "outcome_unknown", &flag) &&
        (!json_object_is_type(flag, json_type_boolean) || json_object_get_boolean(flag))) {
      x->ready = false;
      la_runner_retirement retired = retire_fault(&x->instances[tool->instance], context->tick, context->tick_context);
      la_fail(e, "%s", json_object_is_type(flag, json_type_boolean) ? "Plugin reported an unknown operation outcome" : "Plugin returned an invalid uncertainty flag");
      json_object_object_add(response, "outcome_unknown", json_object_new_boolean(true));
      json_object_object_add(response, "execution_started", json_object_new_boolean(true));
      json_object_object_add(response, "dispatch_sent", json_object_new_boolean(true));
      json_object_object_add(response, "terminal_result_observed", json_object_new_boolean(true));
      json_object_object_add(response, "error", json_object_new_string(e->text));
      json_object_object_add(response, "runner_retired", json_object_new_boolean(retired.exited));
      json_object_object_add(response, "runner_exit_code", json_object_new_int(retired.exit_code));
    }
  }
  /* A nested call may have failed while this instance was still on the stack.
   * Retire it only after the outermost operation has actually unwound. */
  if (!x->ready && !la_runner_busy(x->instances[tool->instance].runner))
    (void)retire_fault(&x->instances[tool->instance], context->tick, context->tick_context);
  return response;
}
int la_extensions_close(la_extensions **handle, la_tick tick, void *context, la_error *e) {
  if (!handle || !*handle) return 0;
  la_extensions *x = *handle;
  if (x->started && x->ready && !x->stopping) {
    x->stopping = true;
    json_object *event = json_object_new_object();
    json_object_object_add(event, "type", json_object_new_string("session.stopping"));
    json_object_object_add(event, "session", json_object_new_string(x->store->id));
    la_error error = {{0}};
    if (la_extensions_session(x, x->store, x->last_run[0] ? x->last_run : NULL, event, tick, context, &error)) {
      x->close_failed = true; x->close_error = error;
    }
    json_object_put(event);
  }
  x->ready = false;
  bool retained = false;
  for (unsigned i = 0; i < x->count; ++i) if (x->instances[i].runner) {
    la_error error = {{0}};
    int rc = la_runner_close(&x->instances[i].runner, tick, context, NULL, &error);
    if (rc < 0) retained = true;
    else if (rc > 0) { x->close_failed = true; x->close_error = error; }
    if (rc) la_fail(e, "%s", error.text);
  }
  if (retained) return 1;
  bool failed = x->close_failed;
  if (failed) la_fail(e, "%s", x->close_error.text);
  for (unsigned i = 0; i < x->count; ++i) json_object_put(x->instances[i].descriptor);
  for (unsigned i = 0; i < x->registered; ++i) { json_object_put(x->tools[i].schema); json_object_put(x->tools[i].identity); }
  json_object_put(x->profile); json_object_put(x->pipeline); free(x); *handle = NULL; return failed ? -1 : 0;
}
static int register_tools(la_extensions *x, unsigned index, la_error *e) {
  instance *p = &x->instances[index]; json_object *list = get(p->descriptor, "tools");
  if (!json_object_is_type(list, json_type_array) || json_object_array_length(list) > 32) return -1;
  const char *origin = la_string(p->descriptor, "id"), *version = la_string(p->descriptor, "version");
  char prefix[65]; if (!hash(origin, strlen(origin), prefix, e)) return -1;
  for (size_t i = 0; i < json_object_array_length(list); ++i) {
    json_object *item = json_object_array_get_idx(list, i);
    const char *const keys[] = {"name", "description", "parameters", "effect"};
    const char *local = la_string(item, "name"), *description = la_string(item, "description"), *effect = la_string(item, "effect");
    if (!exact(item, keys, 4) || !id(local, 48, true) || !description || strlen(description) > 16384 || !effect ||
        (strcmp(effect, "read") && strcmp(effect, "write") && strcmp(effect, "command")) ||
        !json_object_is_type(get(item, "parameters"), json_type_object) || la_schema_check(get(item, "parameters"), e)) return -1;
    registration *tool = &x->tools[x->registered];
    snprintf(tool->name, sizeof(tool->name), "p_%.12s_%s", prefix, local);
    if (find(x, tool->name)) return -1;
    tool->local = local; tool->origin = origin; tool->version = version; tool->instance = index;
    tool->effect = !strcmp(effect, "read") ? LA_EFFECT_READ : !strcmp(effect, "write") ? LA_EFFECT_WRITE : LA_EFFECT_COMMAND;
    tool->schema = copy_json(get(item, "parameters"), e); if (!tool->schema) return -1;
    tool->identity = json_object_new_object(); ++x->registered;
    json_object_object_add(tool->identity, "origin", json_object_new_string(origin));
    json_object_object_add(tool->identity, "version", json_object_new_string(version));
    json_object_object_add(tool->identity, "name", json_object_new_string(tool->name));
    json_object_object_add(tool->identity, "local_name", json_object_new_string(local));
    json_object_object_add(tool->identity, "effect", json_object_new_string(effect));
    json_object_object_add(tool->identity, "description", json_object_new_string(description));
    char schema_hash[65]; if (!json_hash(tool->schema, schema_hash, e)) return -1;
    json_object_object_add(tool->identity, "schema_sha256", json_object_new_string(schema_hash));
    json_object_object_add(tool->identity, "schema_profile", json_object_new_string(LA_SCHEMA_PROFILE));
  }
  return 0;
}
int la_extensions_open(la_extensions **out, const char *path, const char *workspace, int guard_fd, la_tick tick, void *context, la_error *e) {
  e->text[0] = 0;
  if (!out || *out || !workspace || workspace[0] != '/') { la_fail(e, "Invalid extension host admission"); return -1; }
  if (!path) return 0;
  la_extensions *x = calloc(1, sizeof(*x)); if (!x) { la_fail(e, "Cannot allocate extension host"); return -1; }
  *out = x;
  char profile_hash[65]; x->profile = read_json(path, 65536, profile_hash, e);
  const char *const keys[] = {"schema", "node", "runner", "plugins", "timeout_ms"};
  json_object *plugins = get(x->profile, "plugins"), *timeout = get(x->profile, "timeout_ms");
  const char *node = la_string(x->profile, "node"), *runner = la_string(x->profile, "runner");
  if (!exact(x->profile, keys, 5) || !json_object_is_type(get(x->profile, "schema"), json_type_int) || json_object_get_int(get(x->profile, "schema")) != 1 ||
      !node || node[0] != '/' || !runner || runner[0] != '/' || !json_object_is_type(plugins, json_type_array) ||
      !json_object_array_length(plugins) || json_object_array_length(plugins) > PLUGINS || !json_object_is_type(timeout, json_type_int) ||
      json_object_get_int64(timeout) < 1 || json_object_get_int64(timeout) > 600000) goto bad;
  x->timeout = (unsigned)json_object_get_int(timeout);
  json_object *pipeline = json_object_new_array();
  json_object_array_add(pipeline, json_object_new_string(profile_hash)); x->pipeline = pipeline;
  for (size_t i = 0; i < json_object_array_length(plugins); ++i) {
    json_object *file = json_object_array_get_idx(plugins, i);
    const char *manifest = json_object_is_type(file, json_type_string) ? json_object_get_string(file) : NULL;
    if (!manifest || strlen(manifest) != (size_t)json_object_get_string_len(file)) goto bad;
    char manifest_hash[65]; json_object *m = read_json(manifest, 65536, manifest_hash, e);
    const char *const manifest_keys[] = {"schema", "id", "version", "api", "entry", "dependencies"};
    const char *origin = la_string(m, "id"), *version = la_string(m, "version"), *entry = la_string(m, "entry");
    bool valid = exact(m, manifest_keys, 6) && json_object_is_type(get(m, "schema"), json_type_int) && json_object_get_int(get(m, "schema")) == 1 &&
      json_object_is_type(get(m, "api"), json_type_int) && json_object_get_int(get(m, "api")) == 1 && id(origin, 64, false) && version_ok(version) &&
      entry && !strncmp(entry, "./", 2) && json_object_is_type(get(m, "dependencies"), json_type_object) && json_object_object_length(get(m, "dependencies")) <= 32;
    char expected_entry[65];
    if (valid) valid = entry_identity(manifest, entry, expected_entry, e);
    if (!valid) { json_object_put(m); goto bad; }
    for (unsigned j = 0; j < x->count; ++j) if (!strcmp(origin, la_string(x->instances[j].descriptor, "id"))) valid = false;
    if (!valid) { json_object_put(m); goto bad; }
    instance *p = &x->instances[x->count++];
    const char *argv[] = {node, runner, manifest, NULL};
    if (la_runner_spawn_guarded(&p->runner, argv, workspace, guard_fd, e)) { json_object_put(m); return -1; }
    json_object *empty = json_object_new_object();
    p->descriptor = la_runner_call(p->runner, "hello", empty, x->timeout, tick, context, NULL, NULL, e); json_object_put(empty);
    const char *sha = la_string(p->descriptor, "manifest_sha256"), *observed = la_string(p->descriptor, "id"), *observed_version = la_string(p->descriptor, "version");
    const char *runtime = la_string(p->descriptor, "node"), *entry_hash = la_string(p->descriptor, "entry_sha256");
    json_object *hooks = get(p->descriptor, "hooks");
    const char *const descriptor_keys[] = {"protocol", "api", "nested_operations", "node", "id", "version", "manifest_sha256", "entry_sha256", "tools", "hooks", "contributions", "session_events"};
    valid = exact(p->descriptor, descriptor_keys, 12) && json_object_is_type(get(p->descriptor, "protocol"), json_type_int) && json_object_get_int(get(p->descriptor, "protocol")) == 1 &&
      json_object_is_type(get(p->descriptor, "nested_operations"), json_type_int) && json_object_get_int64(get(p->descriptor, "nested_operations")) == 1 &&
      json_object_is_type(get(p->descriptor, "api"), json_type_int) && json_object_get_int(get(p->descriptor, "api")) == 1 &&
      sha && !strcmp(sha, manifest_hash) && observed && !strcmp(observed, origin) && observed_version && !strcmp(observed_version, version) &&
      runtime && !strcmp(runtime, "22.23.0") && entry_hash && !strcmp(entry_hash, expected_entry) &&
      json_object_is_type(hooks, json_type_array) && json_object_array_length(hooks) <= 4 &&
      json_object_is_type(get(p->descriptor, "session_events"), json_type_boolean);
    json_object *contributions = get(p->descriptor, "contributions");
    if (!json_object_is_type(contributions, json_type_array) || json_object_array_length(contributions) > 2) valid = false;
    for (size_t j = 0; valid && j < json_object_array_length(contributions); ++j) {
      json_object *item = json_object_array_get_idx(contributions, j);
      const char *kind = json_object_is_type(item, json_type_string) ? json_object_get_string(item) : NULL;
      if (!kind || strlen(kind) != (size_t)json_object_get_string_len(item) || (strcmp(kind, "prompt") && strcmp(kind, "context"))) valid = false;
      if (j && json_object_equal(item, json_object_array_get_idx(contributions, 0))) valid = false;
    }
    for (size_t j = 0; valid && j < json_object_array_length(hooks); ++j) {
      json_object *item = json_object_array_get_idx(hooks, j);
      const char *name = json_object_is_type(item, json_type_string) ? json_object_get_string(item) : NULL;
      if (!name || strlen(name) != (size_t)json_object_get_string_len(item) ||
          (strcmp(name, "before_request") && strcmp(name, "after_request") && strcmp(name, "before_tool") && strcmp(name, "after_tool"))) valid = false;
      for (size_t k = 0; valid && k < j; ++k) if (json_object_equal(item, json_object_array_get_idx(hooks, k))) valid = false;
    }
    json_object_put(m);
    if (!valid || register_tools(x, (unsigned)i, e)) goto bad;
    json_object_array_add(pipeline, json_object_get(p->descriptor));
  }
  char pipeline_hash[65]; if (!json_hash(pipeline, pipeline_hash, e)) return -1;
  json_object_put(x->pipeline); x->pipeline = json_object_new_string(pipeline_hash); x->ready = true; return 0;
bad:
  if (!*e->text) la_fail(e, "Invalid or incompatible extension registration/profile");
  return -1;
}
