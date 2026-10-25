/* SPDX-License-Identifier: MIT */
#include "mcp_registry.h"
#include "schema.h"
#include "mcp_data.h"
#include "mcp_subscription.h"
#include <errno.h>
#include <fcntl.h>
#include <openssl/crypto.h>
#include <openssl/evp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define PEERS 8u
#define TOOLS 256u
#define READ_CACHE_ENTRIES 16u
#define READ_CACHE_BYTES (1024u * 1024u)
typedef struct {
  unsigned peer;
  char *uri;
  json_object *result;
  size_t bytes;
  int64_t received_at, expires_at;
} resource_cache;
typedef struct {
  struct la_mcp_registry *owner;
  la_mcp *client;
  const char *id;
  unsigned timeout;
  bool changed;
  bool poll_failed, stdio, tool_capability;
  uint64_t notices;
  int64_t expires_at;
  int64_t discovery_received, discovery_expires;
  json_object *discovery, *watch_filter;
  char credential_epoch[LA_ID_BYTES];
  char protocol[16];
  json_object *resources, *templates, *prompts;
  size_t catalog_bytes;
  bool resource_capability, prompt_capability;
} peer;
typedef struct {
  char alias[64];
  const char *name;
  unsigned peer;
  la_effect_class effect;
  json_object *descriptor, *validation, *output, *identity;
} tool;
struct la_mcp_registry {
  peer peers[PEERS]; tool tools[TOOLS];
  unsigned count, registered;
  bool ready, connected, failed, closing, refreshing, pumping, close_failed;
  unsigned active;
  char generation[65], profile_hash[65];
  json_object *profile, *report;
  resource_cache reads[READ_CACHE_ENTRIES];
  size_t read_bytes;
  unsigned read_next;
};
static json_object *get(json_object *o, const char *key) { json_object *v = NULL; json_object_object_get_ex(o, key, &v); return v; }
static bool has(json_object *o, const char *key) { json_object *v = NULL; return json_object_object_get_ex(o, key, &v); }
static bool metadata_fresh(const peer *p) {
  int64_t now = la_monotonic_ms();
  return !p->changed && now < p->expires_at && now < p->discovery_expires;
}
static json_object *copy(json_object *o, la_error *e) {
  json_object *out = NULL;
  if (json_object_deep_copy(o, &out, NULL)) { la_fail(e, "Cannot copy MCP registry contract"); return NULL; }
  return out;
}
static void read_drop(la_mcp_registry *r, unsigned i) {
  resource_cache *c = &r->reads[i];
  r->read_bytes -= c->bytes;
  free(c->uri); json_object_put(c->result); memset(c, 0, sizeof(*c));
}
static void read_clear(la_mcp_registry *r, const peer *p) {
  for (unsigned i = 0; i < READ_CACHE_ENTRIES; ++i)
    if (!p || (r->reads[i].result && r->reads[i].peer == (unsigned)(p-r->peers))) read_drop(r, i);
}
/* Each registry owns its credential/protocol namespace. Only resources/read
 * with the exact URI is cacheable here; callers cannot supply continuation or
 * metadata parameters. Public entries remain private to this owner as well. */
static json_object *read_cached(la_mcp_registry *r, const peer *p, const char *uri,
                                 int64_t *received, la_error *e) {
  int64_t now = la_monotonic_ms();
  for (unsigned i = 0; i < READ_CACHE_ENTRIES; ++i) {
    resource_cache *c = &r->reads[i];
    if (!c->result) continue;
    if (now >= c->expires_at) { read_drop(r, i); continue; }
    if (c->peer == (unsigned)(p-r->peers) && !strcmp(c->uri, uri)) {
      *received = c->received_at; return copy(c->result, e);
    }
  }
  return NULL;
}
static void read_remember(la_mcp_registry *r, const peer *p, const char *uri, json_object *result,
                            size_t bytes, int64_t received, int64_t expiry) {
  if (expiry <= la_monotonic_ms()) return;
  size_t cost = bytes+strlen(uri)+1;
  if (cost > READ_CACHE_BYTES) return;
  la_error ignored = {{0}}; json_object *snapshot = copy(result, &ignored);
  char *key = snapshot ? strdup(uri) : NULL;
  if (!key) { json_object_put(snapshot); return; }
  unsigned slot = r->read_next;
  read_drop(r, slot);
  while (r->read_bytes > READ_CACHE_BYTES-cost) {
    slot = (slot+1)%READ_CACHE_ENTRIES; read_drop(r, slot);
  }
  r->read_next = (slot+1)%READ_CACHE_ENTRIES;
  r->reads[slot] = (resource_cache){.peer = (unsigned)(p-r->peers), .uri = key, .result = snapshot,
    .bytes = cost, .received_at = received, .expires_at = expiry};
  r->read_bytes += cost;
}
static bool digest(const void *data, size_t bytes, char out[65], la_error *e) {
  unsigned char value[32]; unsigned n;
  if (!EVP_Digest(data, bytes, value, &n, EVP_sha256(), NULL) || n != 32) { la_fail(e, "Cannot hash MCP registry identity"); return false; }
  for (unsigned i = 0; i < 32; ++i) snprintf(out+2*i, 3, "%02x", value[i]);
  return true;
}
static bool json_hash(json_object *o, char out[65], la_error *e) {
  size_t n; const char *raw = json_object_to_json_string_length(o, JSON_C_TO_STRING_PLAIN, &n);
  return raw && digest(raw, n, out, e);
}
static bool text(json_object *o, size_t limit, bool empty) {
  return json_object_is_type(o, json_type_string) && (empty || json_object_get_string_len(o)) &&
    (size_t)json_object_get_string_len(o) <= limit && strlen(json_object_get_string(o)) == (size_t)json_object_get_string_len(o);
}
static bool keys(json_object *o, const char *allowed[], size_t count) {
  if (!json_object_is_type(o, json_type_object)) return false;
  json_object_object_foreach(o, key, value) {
    (void)value; bool found = false;
    for (size_t i = 0; i < count; ++i) if (!strcmp(key, allowed[i])) found = true;
    if (!found) return false;
  }
  return true;
}
static bool identifier(const char *s) {
  return s && *s && strlen(s) <= 64 && *s >= 'a' && *s <= 'z' &&
    strspn(s, "abcdefghijklmnopqrstuvwxyz0123456789-") == strlen(s);
}
static bool variable(const char *s) {
  return s && *s && strlen(s) <= 128 && !(*s >= '0' && *s <= '9') &&
    strspn(s, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_") == strlen(s);
}
static bool token(json_object *v) {
  return text(v, 4096, false) && strspn(json_object_get_string(v), "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~+/=") == (size_t)json_object_get_string_len(v);
}
bool la_mcp_credentials_valid(json_object *o) {
  if (!json_object_is_type(o, json_type_object) || json_object_object_length(o) > 8) return false;
  json_object_object_foreach(o, key, value) { if (!variable(key) || !token(value)) return false; }
  return true;
}
void la_mcp_credentials_free(json_object **o) {
  if (!o || !*o) return;
  json_object_object_foreach(*o, key, value) {
    (void)key;
    if (json_object_is_type(value, json_type_string)) OPENSSL_cleanse((char *)json_object_get_string(value), (size_t)json_object_get_string_len(value));
  }
  json_object_put(*o); *o = NULL;
}
static json_object *profile_read(const char *path, char sha[65], la_error *e) {
  if (!path || path[0] != '/' || strlen(path) >= LA_PATH_LIMIT) { la_fail(e, "Use an absolute MCP profile path"); return NULL; }
  int fd = open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW); struct stat st;
  if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 0 || st.st_size > 65536) {
    if (fd >= 0) close(fd);
    la_fail(e, "MCP profile must be a bounded regular non-symlink file"); return NULL;
  }
  char bytes[65537]; size_t n = 0;
  while (n < sizeof(bytes)) {
    ssize_t got = read(fd, bytes+n, sizeof(bytes)-n);
    if (got < 0 && errno == EINTR) continue;
    if (got < 0) { close(fd); la_fail(e, "Cannot read MCP profile"); return NULL; }
    if (!got) break;
    n += (size_t)got;
  }
  close(fd);
  if (n > 65536 || !digest(bytes, n, sha, e)) { la_fail(e, "MCP profile exceeds its bound"); return NULL; }
  return la_json(bytes, n, e);
}
static bool profile_valid(json_object *profile, la_error *e) {
  const char *root_keys[] = {"schema", "timeout_ms", "servers"};
  json_object *servers = get(profile, "servers"), *timeout = get(profile, "timeout_ms");
  if (!keys(profile, root_keys, 3) || !json_object_is_type(get(profile, "schema"), json_type_int) || json_object_get_int64(get(profile, "schema")) != 1 ||
      !json_object_is_type(timeout, json_type_int) || json_object_get_int64(timeout) < 1 || json_object_get_int64(timeout) > 600000 ||
      !json_object_is_type(servers, json_type_array) || !json_object_array_length(servers) || json_object_array_length(servers) > PEERS) goto invalid;
  for (size_t i = 0; i < json_object_array_length(servers); ++i) {
    json_object *server = json_object_array_get_idx(servers, i), *tools = get(server, "tools");
    const char *allowed[] = {"id", "transport", "protocol", "argv", "url", "bearer_env", "ca_file", "tools", "watch_resources"};
    const char *id = la_string(server, "id"), *transport = la_string(server, "transport"), *protocol = la_string(server, "protocol");
    if (!keys(server, allowed, 9) || !identifier(id) || !transport || !protocol ||
        (strcmp(protocol, "auto") && strcmp(protocol, "2025-11-25") && strcmp(protocol, "2026-07-28")) ||
        !json_object_is_type(tools, json_type_array) || json_object_array_length(tools) > 32) goto invalid;
    if (has(server, "watch_resources")) {
      json_object *filter = json_object_new_object();
      json_object_object_add(filter, "resourceSubscriptions", json_object_get(get(server, "watch_resources")));
      la_error ignored = {{0}}; int rc = la_mcp_subscription_filter(filter, &ignored); json_object_put(filter);
      if (rc) goto invalid;
    }
    for (size_t j = 0; j < i; ++j) if (!strcmp(id, la_string(json_object_array_get_idx(servers, j), "id"))) goto invalid;
    for (size_t j = 0; j < json_object_array_length(tools); ++j) {
      json_object *t = json_object_array_get_idx(tools, j); const char *tool_keys[] = {"name", "effect"};
      const char *effect = la_string(t, "effect");
      if (!keys(t, tool_keys, 2) || !text(get(t, "name"), 128, false) || !effect ||
          (strcmp(effect, "read") && strcmp(effect, "write") && strcmp(effect, "command"))) goto invalid;
      for (size_t k = 0; k < j; ++k) if (!strcmp(la_string(t, "name"), la_string(json_object_array_get_idx(tools, k), "name"))) goto invalid;
    }
    if (!strcmp(transport, "stdio")) {
      json_object *argv = get(server, "argv");
      if (has(server, "url") || has(server, "bearer_env") || has(server, "ca_file") || !json_object_is_type(argv, json_type_array) ||
          !json_object_array_length(argv) || json_object_array_length(argv) > 64) goto invalid;
      size_t bytes = 0;
      for (size_t j = 0; j < json_object_array_length(argv); ++j) {
        json_object *arg = json_object_array_get_idx(argv, j);
        if (!text(arg, 4095, j != 0) || (!j && *json_object_get_string(arg) != '/')) goto invalid;
        bytes += (size_t)json_object_get_string_len(arg)+1;
      }
      if (bytes > 16384) goto invalid;
    } else if (!strcmp(transport, "http")) {
      if (has(server, "argv") || !text(get(server, "url"), 4095, false) ||
          (has(server, "bearer_env") && !variable(la_string(server, "bearer_env"))) ||
          (has(server, "ca_file") && (!text(get(server, "ca_file"), 4095, false) || *la_string(server, "ca_file") != '/'))) goto invalid;
    } else goto invalid;
  }
  return true;
invalid:
  la_fail(e, "Invalid MCP profile, server identity, explicit tool policy or transport configuration"); return false;
}
json_object *la_mcp_profile_credentials(const char *path, la_error *e) {
  json_object *result = json_object_new_object();
  if (!path) return result;
  char sha[65]; json_object *profile = profile_read(path, sha, e);
  if (!profile_valid(profile, e)) { json_object_put(profile); la_mcp_credentials_free(&result); return NULL; }
  json_object *servers = get(profile, "servers");
  for (size_t i = 0; i < json_object_array_length(servers); ++i) {
    const char *name = la_string(json_object_array_get_idx(servers, i), "bearer_env");
    if (!name) continue;
    const char *value = getenv(name);
    json_object *v = value ? json_object_new_string(value) : NULL;
    if (!token(v)) {
      json_object_put(v); json_object_put(profile); la_mcp_credentials_free(&result);
      la_fail(e, "MCP bearer credential reference is missing or invalid"); return NULL;
    }
    json_object_object_add(result, name, v);
  }
  json_object_put(profile); return result;
}
static tool *find(la_mcp_registry *r, const char *name) {
  if (r && name) for (unsigned i = 0; i < r->registered; ++i) if (!strcmp(r->tools[i].alias, name)) return &r->tools[i];
  return NULL;
}
bool la_mcp_registry_has(la_mcp_registry *r, const char *name) { return find(r, name) != NULL; }
bool la_mcp_registry_alive(const la_mcp_registry *r) {
  if (!r) return true;
  if (!r->connected || r->failed || r->closing) return false;
  for (unsigned i = 0; i < r->count; ++i) if (!la_mcp_ready(r->peers[i].client)) return false;
  return true;
}
bool la_mcp_registry_ready(const la_mcp_registry *r) {
  if (!r) return true;
  if (!r->ready || !la_mcp_registry_alive(r)) return false;
  for (unsigned i = 0; i < r->count; ++i) if (r->peers[i].changed) return false;
  return true;
}
const char *la_mcp_registry_generation(const la_mcp_registry *r) { return r && *r->generation ? r->generation : NULL; }
unsigned la_mcp_registry_timeout(la_mcp_registry *r, const char *name) { tool *t = find(r, name); return t ? r->peers[t->peer].timeout : 600000; }
static void invalidate(peer *p) {
  read_clear(p->owner, p);
  p->changed = true;
  if (p->notices == UINT64_MAX) p->owner->failed = true;
  else ++p->notices;
}
static int notification(void *opaque, const char *method, json_object *params, la_error *e) {
  (void)params; (void)e; peer *p = opaque;
  if (!strcmp(method, "notifications/tools/list_changed") || !strcmp(method, "notifications/resources/list_changed") ||
      !strcmp(method, "notifications/prompts/list_changed") || !strcmp(method, "notifications/resources/updated")) {
    invalidate(p);
  }
  return 0;
}
int la_mcp_registry_poll(la_mcp_registry *r, la_error *e) {
  if (!r || r->pumping || r->closing) return 0;
  r->pumping = true; int rc = 0;
  for (unsigned i = 0; i < r->count; ++i) {
    peer *p = &r->peers[i];
    if (p->poll_failed || !la_mcp_ready(p->client) || la_mcp_busy(p->client)) continue;
    if (la_mcp_poll(p->client, 0, e)) {
      p->poll_failed = true; invalidate(p);
      if (!la_mcp_ready(p->client)) r->failed = true;
      rc = -1;
    }
  }
  r->pumping = false; return rc;
}
/* x-mcp-header is an annotation, not a validation assertion. Preserve it in
 * the admitted descriptor/header codec; validate the remaining explicit subset. */
static bool strip_headers(json_object *schema, unsigned depth) {
  if (depth > 32) return false;
  if (!json_object_is_type(schema, json_type_object)) return true;
  json_object_object_del(schema, "x-mcp-header");
  json_object *props = get(schema, "properties");
  if (json_object_is_type(props, json_type_object)) {
    json_object_object_foreach(props, key, child) { (void)key; if (!strip_headers(child, depth+1)) return false; }
  }
  const char *children[] = {"items", "additionalProperties", "not"};
  for (unsigned i = 0; i < 3; ++i) if (!strip_headers(get(schema, children[i]), depth+1)) return false;
  const char *arrays[] = {"anyOf", "allOf", "oneOf"};
  for (unsigned i = 0; i < 3; ++i) {
    json_object *a = get(schema, arrays[i]);
    for (size_t j = 0; json_object_is_type(a, json_type_array) && j < json_object_array_length(a); ++j)
      if (!strip_headers(json_object_array_get_idx(a, j), depth+1)) return false;
  }
  return true;
}
static json_object *validation_schema(json_object *schema, la_error *e) {
  json_object *v = copy(schema, e);
  if (!v || !strip_headers(v, 0) || la_schema_check(v, e)) { json_object_put(v); return NULL; }
  return v;
}
static int cache_page(peer *p, json_object *result, int64_t received, int *scope, la_error *e) {
  int current; int64_t expiry;
  if (la_mcp_data_cache_hint(result, received, &expiry, &current, e)) return -1;
  if (*scope >= 0 && *scope != current) {
    la_fail(e, "MCP catalog caching hints have inconsistent page scopes"); return -1;
  }
  *scope = current;
  if (expiry < p->expires_at) p->expires_at = expiry;
  return 0;
}
static json_object *enumerate(peer *p, const char *method, const char *field, const char *identity, const char *kind,
                                int64_t deadline, la_tick tick, void *context, la_error *e) {
  json_object *all = json_object_new_array(), *cursor = NULL, *seen = json_object_new_array();
  int scope = -1;
  for (unsigned page = 0; page < 32; ++page) {
    int64_t left = deadline-la_monotonic_ms();
    if (left <= 0) { la_fail(e, "MCP catalog startup deadline exceeded"); break; }
    json_object *params = json_object_new_object();
    if (cursor) json_object_object_add(params, "cursor", json_object_get(cursor));
    json_object *result = la_mcp_request(p->client, method, params, (unsigned)left, tick, context, e); json_object_put(params);
    if (!result && !page && !strcmp(method, "resources/templates/list")) {
      json_object *error = la_mcp_remote_error(p->client);
      bool unsupported = json_object_is_type(get(error, "code"), json_type_int) && json_object_get_int64(get(error, "code")) == -32601;
      json_object_put(error);
      if (unsupported) { e->text[0] = 0; json_object_put(seen); return all; }
    }
    int64_t received = la_monotonic_ms();
    json_object *items = get(result, field), *next = get(result, "nextCursor");
    const char *type = la_string(result, "resultType");
    size_t bytes = 0; if (result) (void)json_object_to_json_string_length(result, JSON_C_TO_STRING_PLAIN, &bytes);
    bool valid = result && (!type || !strcmp(type, "complete")) && json_object_is_type(items, json_type_array) &&
      json_object_array_length(all)+json_object_array_length(items) <= TOOLS && bytes <= 1048576-p->catalog_bytes &&
      (!next || text(next, 1024, true));
    for (size_t i = 0; valid && i < json_object_array_length(items); ++i) {
      json_object *item = json_object_array_get_idx(items, i);
      if (!json_object_is_type(item, json_type_object) || !text(get(item, identity), !strcmp(identity, "name") ? 128 : 4095, false) ||
          (kind && !la_mcp_data_descriptor(item, kind))) { valid = false; break; }
      for (size_t j = 0; j < json_object_array_length(all); ++j)
        if (!strcmp(la_string(item, identity), la_string(json_object_array_get_idx(all, j), identity))) valid = false;
      if (valid) json_object_array_add(all, json_object_get(item));
    }
    if (valid && next) for (size_t i = 0; i < json_object_array_length(seen); ++i)
      if (json_object_equal(next, json_object_array_get_idx(seen, i))) valid = false;
    if (valid && cache_page(p, result, received, &scope, e)) valid = false;
    if (!valid) { json_object_put(result); if (!*e->text) la_fail(e, "MCP catalog is malformed, duplicated, incomplete or over its bound"); break; }
    p->catalog_bytes += bytes; json_object_put(cursor); cursor = next ? json_object_get(next) : NULL;
    if (next) json_object_array_add(seen, json_object_get(next));
    json_object_put(result);
    if (!cursor) { json_object_put(seen); return all; }
  }
  json_object_put(cursor); json_object_put(seen); json_object_put(all);
  if (!*e->text) la_fail(e, "MCP catalog exceeds its page bound");
  return NULL;
}
static void rejected(la_mcp_registry *r, peer *p, const char *name, const char *reason) {
  json_object *item = json_object_new_object();
  json_object_object_add(item, "server", json_object_new_string(p->id));
  json_object_object_add(item, "name", json_object_new_string(name));
  json_object_object_add(item, "reason", json_object_new_string(reason));
  json_object_array_add(get(r->report, "rejected"), item);
}
static int register_tool(la_mcp_registry *r, unsigned index, json_object *descriptor, json_object *policy, la_error *e) {
  peer *p = &r->peers[index]; const char *name = la_string(policy, "name");
  json_object *input = get(descriptor, "inputSchema"), *output = get(descriptor, "outputSchema");
  const char *root_type = la_string(input, "type"), *tasks = la_string(get(descriptor, "execution"), "taskSupport");
  la_error problem = {{0}};
  json_object *validation = descriptor ? validation_schema(input, &problem) : NULL;
  json_object *validated_output = output ? validation_schema(output, &problem) : NULL;
  bool valid = descriptor && root_type && !strcmp(root_type, "object") && validation && (!has(descriptor, "outputSchema") || validated_output) &&
    (!has(descriptor, "description") || text(get(descriptor, "description"), 8192, true)) && (!tasks || strcmp(tasks, "required"));
  if (valid && la_mcp_tool_schema(p->client, name, input, &problem)) valid = false;
  if (!valid) {
    rejected(r, p, name, !descriptor ? "not_available" : "unsupported_or_invalid_contract");
    json_object_put(validation); json_object_put(validated_output); return 0;
  }
  if (r->registered == TOOLS) { json_object_put(validation); json_object_put(validated_output); la_fail(e, "MCP registry exceeds its tool bound"); return -1; }
  tool *t = &r->tools[r->registered++]; t->descriptor = json_object_get(descriptor); t->name = la_string(t->descriptor, "name");
  t->validation = validation; t->output = validated_output; t->peer = index;
  const char *effect = la_string(policy, "effect"); t->effect = !strcmp(effect, "read") ? LA_EFFECT_READ : !strcmp(effect, "write") ? LA_EFFECT_WRITE : LA_EFFECT_COMMAND;
  char material[195], sha[65], suffix[33]; snprintf(material, sizeof(material), "%s\n%s", p->id, name);
  if (!digest(material, strlen(material), sha, e)) return -1;
  size_t n = 0;
  for (const unsigned char *c = (const unsigned char *)name; *c && n < 32; ++c)
    suffix[n++] = (*c >= 'a' && *c <= 'z') || (*c >= 'A' && *c <= 'Z') || (*c >= '0' && *c <= '9') || *c == '_' ? (char)*c : '_';
  suffix[n] = 0; snprintf(t->alias, sizeof(t->alias), "m_%.12s_%s", sha, suffix);
  for (unsigned i = 0; i+1 < r->registered; ++i) if (!strcmp(t->alias, r->tools[i].alias)) { la_fail(e, "MCP tool aliases collide"); return -1; }
  t->identity = json_object_new_object();
  json_object_object_add(t->identity, "origin", json_object_new_string("mcp"));
  json_object_object_add(t->identity, "server", json_object_new_string(p->id));
  json_object_object_add(t->identity, "name", json_object_new_string(name));
  json_object_object_add(t->identity, "alias", json_object_new_string(t->alias));
  json_object_object_add(t->identity, "effect", json_object_new_string(effect));
  json_object_object_add(t->identity, "schema_profile", json_object_new_string(LA_SCHEMA_PROFILE));
  if (*p->credential_epoch) json_object_object_add(t->identity, "credential_epoch", json_object_new_string(p->credential_epoch));
  if (!json_hash(descriptor, sha, e)) return -1;
  json_object_object_add(t->identity, "descriptor_sha256", json_object_new_string(sha));
  return 0;
}
static void catalog_clear(la_mcp_registry *r) {
  for (unsigned i = 0; i < r->registered; ++i) {
    tool *t = &r->tools[i]; json_object_put(t->descriptor); json_object_put(t->validation); json_object_put(t->output); json_object_put(t->identity);
  }
  memset(r->tools, 0, sizeof(r->tools)); r->registered = 0;
  for (unsigned i = 0; i < r->count; ++i) {
    peer *p = &r->peers[i]; json_object_put(p->resources); json_object_put(p->templates); json_object_put(p->prompts);
    p->resources = p->templates = p->prompts = NULL;
    json_object_put(p->discovery); p->discovery = NULL;
  }
  json_object_put(r->report); r->report = NULL;
}
static void catalog_begin(la_mcp_registry *r) {
  r->report = json_object_new_object(); json_object_object_add(r->report, "rejected", json_object_new_array());
}
static int catalog_peer(la_mcp_registry *r, unsigned i, int64_t deadline,
                          la_tick tick, void *context, la_error *e) {
  peer *p = &r->peers[i]; json_object *config = json_object_array_get_idx(get(r->profile, "servers"), i), *policies = get(config, "tools");
  p->catalog_bytes = 0; p->expires_at = INT64_MAX;
    json_object *catalog = p->tool_capability ? enumerate(p, "tools/list", "tools", "name", NULL, deadline, tick, context, e) : json_object_new_array();
    if (!catalog) { return -1; }
    for (size_t j = 0; j < json_object_array_length(policies); ++j) {
      json_object *policy = json_object_array_get_idx(policies, j), *descriptor = NULL;
      for (size_t k = 0; k < json_object_array_length(catalog); ++k) {
        json_object *candidate = json_object_array_get_idx(catalog, k);
        if (!strcmp(la_string(candidate, "name"), la_string(policy, "name"))) descriptor = candidate;
      }
      if (register_tool(r, (unsigned)i, descriptor, policy, e)) { json_object_put(catalog); return -1; }
    }
    json_object_put(catalog);
    p->resources = p->resource_capability ? enumerate(p, "resources/list", "resources", "uri", "resource", deadline, tick, context, e) : json_object_new_array();
    if (!p->resources) { return -1; }
    p->templates = p->resource_capability ? enumerate(p, "resources/templates/list", "resourceTemplates", "uriTemplate", "template", deadline, tick, context, e) : json_object_new_array();
    if (!p->templates) { return -1; }
    p->prompts = p->prompt_capability ? enumerate(p, "prompts/list", "prompts", "name", "prompt", deadline, tick, context, e) : json_object_new_array();
    if (!p->prompts) { return -1; }
  return 0;
}
static int catalog_finish(la_mcp_registry *r, la_error *e) {
  json_object *snapshot = json_object_new_array();
  json_object_array_add(snapshot, json_object_new_string(r->profile_hash));
  for (unsigned i = 0; i < r->count; ++i) {
    peer *p = &r->peers[i]; json_object *peer_identity = json_object_new_object();
    json_object_object_add(peer_identity, "id", json_object_new_string(p->id));
    json_object_object_add(peer_identity, "protocol", json_object_new_string(p->protocol));
    json_object_object_add(peer_identity, "capabilities", json_object_get(get(p->discovery, "capabilities")));
    if (*p->credential_epoch) json_object_object_add(peer_identity, "credential_epoch", json_object_new_string(p->credential_epoch));
    json_object_object_add(peer_identity, "resources", json_object_get(p->resources));
    json_object_object_add(peer_identity, "resourceTemplates", json_object_get(p->templates));
    json_object_object_add(peer_identity, "prompts", json_object_get(p->prompts));
    json_object_array_add(snapshot, peer_identity);
  }
  for (unsigned i = 0; i < r->registered; ++i) json_object_array_add(snapshot, json_object_get(r->tools[i].identity));
  json_object_array_add(snapshot, json_object_get(get(r->report, "rejected")));
  bool hashed = json_hash(snapshot, r->generation, e); json_object_put(snapshot);
  if (!hashed) return -1;
  json_object_object_add(r->report, "generation", json_object_new_string(r->generation));
  json_object_object_add(r->report, "servers", json_object_new_int((int)r->count));
  json_object_object_add(r->report, "tools", json_object_new_int((int)r->registered));
  size_t resources = 0, templates = 0, prompts = 0;
  for (unsigned i = 0; i < r->count; ++i) {
    resources += json_object_array_length(r->peers[i].resources);
    templates += json_object_array_length(r->peers[i].templates);
    prompts += json_object_array_length(r->peers[i].prompts);
  }
  json_object_object_add(r->report, "resources", json_object_new_uint64(resources));
  json_object_object_add(r->report, "resource_templates", json_object_new_uint64(templates));
  json_object_object_add(r->report, "prompts", json_object_new_uint64(prompts));
  return 0;
}
static int watch_start(peer *, json_object *, json_object *, int64_t, la_tick, void *, la_error *);
static void capability_flags(peer *p) {
  json_object *capabilities = get(p->discovery, "capabilities");
  p->tool_capability = json_object_is_type(get(capabilities, "tools"), json_type_object);
  p->resource_capability = json_object_is_type(get(capabilities, "resources"), json_type_object);
  p->prompt_capability = json_object_is_type(get(capabilities, "prompts"), json_type_object);
}
static int discovery_refresh(peer *p, int64_t deadline, la_tick tick, void *context, la_error *e) {
  if (strcmp(p->protocol, "2026-07-28") || la_monotonic_ms() < p->discovery_expires) return 0;
  int64_t left = deadline-la_monotonic_ms(), received;
  json_object *info = left > 0 ? la_mcp_discover(p->client, (unsigned)left, &received, tick, context, e) : NULL;
  if (!info) { if (!*e->text) la_fail(e, "MCP discovery refresh deadline elapsed"); return -1; }
  int scope; int64_t expiry;
  if (la_mcp_data_cache_hint(info, received, &expiry, &scope, e)) { json_object_put(info); return -1; }
  json_object_put(p->discovery); p->discovery = info;
  p->discovery_received = received; p->discovery_expires = expiry;
  capability_flags(p); return 0;
}
static int catalog_build(la_mcp_registry *r, la_mcp_registry *live, la_tick tick, void *context, la_error *e) {
  catalog_begin(r);
  for (unsigned i = 0; i < r->count; ++i) {
    peer *p = &r->peers[i]; int64_t deadline = la_monotonic_ms()+p->timeout;
    if (discovery_refresh(p, deadline, tick, context, e) || catalog_peer(r, i, deadline, tick, context, e)) return -1;
    json_object *config = json_object_array_get_idx(get(r->profile, "servers"), i);
    if (watch_start(&live->peers[i], get(p->discovery, "capabilities"), config, deadline, tick, context, e)) return -1;
  }
  return catalog_finish(r, e);
}
int la_mcp_registry_refresh(la_mcp_registry *r, bool access, la_tick tick, void *context, la_error *e) {
  if (!r) return 0;
  if (!la_mcp_registry_alive(r) || r->refreshing || r->active) { la_fail(e, "MCP refresh requires live peers and a quiescent owner"); return -1; }
  for (unsigned i = 0; i < r->count; ++i) if (la_mcp_busy(r->peers[i].client)) {
    la_fail(e, "MCP refresh cannot replace bindings during a request"); return -1;
  }
  la_error observed = {{0}}; (void)la_mcp_registry_poll(r, &observed);
  if (!la_mcp_registry_alive(r)) { la_fail(e, "MCP peer stopped before catalog refresh"); return -1; }
  bool needed = !la_mcp_registry_ready(r); int64_t now = la_monotonic_ms();
  for (unsigned i = 0; access && i < r->count; ++i)
    if (now >= r->peers[i].expires_at || now >= r->peers[i].discovery_expires) needed = true;
  if (!needed) return 0;
  la_mcp_registry *next = calloc(1, sizeof(*next));
  if (!next) { la_fail(e, "Cannot allocate an atomic MCP catalog refresh"); return -1; }
  next->profile = r->profile; next->count = r->count; memcpy(next->profile_hash, r->profile_hash, sizeof(r->profile_hash));
  uint64_t notices[PEERS];
  for (unsigned i = 0; i < r->count; ++i) {
    next->peers[i] = r->peers[i]; next->peers[i].resources = next->peers[i].templates = next->peers[i].prompts = NULL;
    next->peers[i].discovery = json_object_get(r->peers[i].discovery);
    next->peers[i].watch_filter = NULL;
    notices[i] = r->peers[i].notices;
  }
  r->refreshing = true; r->ready = false;
  read_clear(r, NULL);
  int rc = catalog_build(next, r, tick, context, e);
  (void)la_mcp_registry_poll(r, &observed);
  if (!rc && !la_mcp_registry_alive(r)) { la_fail(e, "MCP peer stopped during catalog refresh"); rc = -1; }
  for (unsigned i = 0; !rc && i < r->count; ++i) if (notices[i] != r->peers[i].notices) {
    la_fail(e, "MCP catalog changed during refresh; no partial snapshot was published"); rc = -1;
  }
  if (!rc) {
    catalog_clear(r);
    memcpy(r->tools, next->tools, sizeof(r->tools)); memset(next->tools, 0, sizeof(next->tools));
    r->registered = next->registered; next->registered = 0;
    for (unsigned i = 0; i < r->count; ++i) {
      peer *p = &r->peers[i], *n = &next->peers[i];
      p->resources = n->resources; p->templates = n->templates; p->prompts = n->prompts;
      p->discovery = n->discovery; n->discovery = NULL;
      p->discovery_received = n->discovery_received; p->discovery_expires = n->discovery_expires;
      p->tool_capability = n->tool_capability; p->resource_capability = n->resource_capability; p->prompt_capability = n->prompt_capability;
      n->resources = n->templates = n->prompts = NULL;
      p->catalog_bytes = n->catalog_bytes; p->expires_at = n->expires_at; p->changed = false;
    }
    r->report = next->report; next->report = NULL;
    memcpy(r->generation, next->generation, sizeof(r->generation)); r->ready = true;
  }
  catalog_clear(next); free(next); r->refreshing = false; return rc;
}
static int watch_start(peer *p, json_object *capabilities, json_object *config, int64_t deadline,
                           la_tick tick, void *context, la_error *e) {
  bool modern = !strcmp(p->protocol, "2026-07-28"); json_object *filter = json_object_new_object();
  const char *kinds[] = {"tools", "resources", "prompts"};
  const char *flags[] = {"toolsListChanged", "resourcesListChanged", "promptsListChanged"};
  for (unsigned i = 0; i < 3; ++i) {
    json_object *cap = get(capabilities, kinds[i]);
    if (json_object_is_type(cap, json_type_object) && (modern || json_object_get_boolean(get(cap, "listChanged"))))
      json_object_object_add(filter, flags[i], json_object_new_boolean(true));
  }
  json_object *uris = get(config, "watch_resources");
  if (uris && json_object_array_length(uris) && json_object_is_type(get(capabilities, "resources"), json_type_object)) {
    json_object_object_add(filter, "resourceSubscriptions", json_object_get(uris));
  }
  if (p->watch_filter && json_object_equal(p->watch_filter, filter)) { json_object_put(filter); return 0; }
  if (p->watch_filter) {
    int stopped = la_mcp_unlisten(p->client, e);
    json_object_put(p->watch_filter); p->watch_filter = NULL;
    if (stopped) { json_object_put(filter); p->poll_failed = true; return -1; }
  }
  p->poll_failed = false;
  int rc = 0;
  if (json_object_object_length(filter) || (!modern && p->stdio)) {
    int64_t left = deadline-la_monotonic_ms();
    rc = left > 0 ? la_mcp_listen(p->client, filter, (unsigned)left, tick, context, e) : -1;
    if (rc && la_mcp_ready(p->client)) { p->poll_failed = true; rc = 0; e->text[0] = 0; }
  }
  if (!rc) p->watch_filter = json_object_get(filter);
  json_object_put(filter); return rc;
}
int la_mcp_registry_open(la_mcp_registry **out, const char *path, const char *workspace, int guard_fd,
                           json_object *credentials, la_tick tick, void *context, la_error *e) {
  if (!out || *out || !workspace || workspace[0] != '/' || (credentials && !la_mcp_credentials_valid(credentials))) { la_fail(e, "Invalid MCP registry admission"); return -1; }
  if (!path) return 0;
  la_mcp_registry *r = calloc(1, sizeof(*r)); if (!r) { la_fail(e, "Cannot allocate MCP registry"); return -1; }
  *out = r; r->profile = profile_read(path, r->profile_hash, e);
  if (!profile_valid(r->profile, e)) return -1;
  catalog_begin(r); uint64_t notices[PEERS];
  json_object *servers = get(r->profile, "servers");
  for (size_t i = 0; i < json_object_array_length(servers); ++i) {
    peer *p = &r->peers[r->count++]; p->owner = r;
    json_object *config = json_object_array_get_idx(servers, i); p->id = la_string(config, "id");
    p->timeout = (unsigned)json_object_get_int(get(r->profile, "timeout_ms"));
    const char *protocol = la_string(config, "protocol");
    la_mcp_options options = {.profile = !strcmp(protocol, "auto") ? LA_MCP_AUTO : !strcmp(protocol, "2025-11-25") ? LA_MCP_2025 : LA_MCP_2026,
      .timeout_ms = p->timeout, .guard_fd = guard_fd, .notification = notification, .notification_context = p};
    int64_t deadline = la_monotonic_ms()+p->timeout;
    int rc;
    p->stdio = !strcmp(la_string(config, "transport"), "stdio");
    if (p->stdio) {
      const char *argv[65] = {0}; json_object *args = get(config, "argv");
      for (size_t j = 0; j < json_object_array_length(args); ++j) argv[j] = json_object_get_string(json_object_array_get_idx(args, j));
      rc = la_mcp_stdio_open(&p->client, argv, workspace, &options, tick, context, e);
    } else {
      const char *name = la_string(config, "bearer_env"), *bearer = name ? credentials ? la_string(credentials, name) : getenv(name) : NULL;
      if (name && !bearer) { la_fail(e, "MCP bearer credential reference is missing"); return -1; }
      /* Reopening authenticated peers cannot prove the old account/scope.
       * A fresh epoch invalidates saved proposals without storing token hashes. */
      if (name && la_id(p->credential_epoch, e)) { return -1; }
      rc = la_mcp_http_open_token(&p->client, la_string(config, "url"), bearer, la_string(config, "ca_file"), &options, tick, context, e);
    }
    if (rc) { return -1; }
    json_object *info = la_mcp_info(p->client);
    p->discovery = json_object_get(get(info, "discovery"));
    p->discovery_received = json_object_get_int64(get(info, "received_ms"));
    capability_flags(p);
    json_object *capabilities = get(p->discovery, "capabilities"), *policies = get(config, "tools");
    if (!p->tool_capability && json_object_array_length(policies)) {
      json_object_put(info); la_fail(e, "MCP server does not advertise tools"); return -1;
    }
    snprintf(p->protocol, sizeof(p->protocol), "%s", la_string(info, "protocol"));
    p->discovery_expires = INT64_MAX;
    int scope;
    if ((!strcmp(p->protocol, "2026-07-28") &&
         la_mcp_data_cache_hint(p->discovery, p->discovery_received, &p->discovery_expires, &scope, e)) ||
        (!p->resource_capability && get(config, "watch_resources") && json_object_array_length(get(config, "watch_resources")))) {
      if (!*e->text) la_fail(e, "MCP resource watching requires an advertised resource capability");
      json_object_put(info); return -1;
    }
    rc = watch_start(p, capabilities, config, deadline, tick, context, e); json_object_put(info);
    if (rc) { if (!*e->text) la_fail(e, "MCP subscription startup failed"); return -1; }
    notices[i] = p->notices; p->changed = false;
    if (catalog_peer(r, (unsigned)i, deadline, tick, context, e)) return -1;
  }
  la_error observed = {{0}}; (void)la_mcp_registry_poll(r, &observed);
  for (unsigned i = 0; i < r->count; ++i) if (notices[i] != r->peers[i].notices) {
    la_fail(e, "MCP catalog changed during startup; no snapshot was admitted"); return -1;
  }
  if (catalog_finish(r, e)) return -1;
  r->connected = r->ready = true;
  if (!la_mcp_registry_ready(r)) { la_fail(e, "MCP peer stopped during catalog startup"); return -1; }
  return 0;
}
int la_mcp_registry_validate(la_mcp_registry *r, const char *name, json_object *args, la_effect_class *effect, la_error *e) {
  tool *t = find(r, name);
  if (!t || !la_mcp_registry_ready(r)) { la_fail(e, "MCP tool registration is unavailable"); return -1; }
  if (!json_object_is_type(args, json_type_object) || la_schema_match(t->validation, args, e)) return -1;
  *effect = t->effect; return 0;
}
json_object *la_mcp_registry_identity(la_mcp_registry *r, const char *name, la_error *e) {
  tool *t = find(r, name); return t ? copy(t->identity, e) : NULL;
}
json_object *la_mcp_registry_status(const la_mcp_registry *r) {
  if (!r) return NULL;
  json_object *result = json_object_new_object(), *peers = json_object_new_array();
  json_object_object_add(result, "generation", *r->generation ? json_object_new_string(r->generation) : NULL);
  json_object_object_add(result, "ready", json_object_new_boolean(la_mcp_registry_ready(r)));
  json_object_object_add(result, "alive", json_object_new_boolean(la_mcp_registry_alive(r)));
  unsigned entries = 0;
  for (unsigned i = 0; i < READ_CACHE_ENTRIES; ++i) if (r->reads[i].result) ++entries;
  json_object *cache = json_object_new_object();
  json_object_object_add(cache, "entries", json_object_new_int((int)entries));
  json_object_object_add(cache, "encoded_bytes", json_object_new_uint64(r->read_bytes));
  json_object_object_add(result, "resource_cache", cache);
  json_object_object_add(result, "peers", peers);
  for (unsigned i = 0; i < r->count; ++i) {
    const peer *p = &r->peers[i]; json_object *entry = json_object_new_object();
    json_object_object_add(entry, "server", json_object_new_string(p->id ? p->id : ""));
    json_object_object_add(entry, "invalidated", json_object_new_boolean(p->changed));
    json_object_object_add(entry, "notifications", json_object_new_uint64(p->notices));
    json_object_object_add(entry, "catalog_fresh", json_object_new_boolean(r->ready && metadata_fresh(p)));
    json_object_object_add(entry, "subscription_state", json_object_new_string(la_mcp_listen_state(p->client)));
    json_object_array_add(peers, entry);
  }
  return result;
}
json_object *la_mcp_registry_report(la_mcp_registry *r, la_error *e) {
  json_object *result = r && r->report ? copy(r->report, e) : json_object_new_object();
  if (!result || !r) return result;
  json_object_object_add(result, "ready", json_object_new_boolean(la_mcp_registry_ready(r)));
  json_object_object_add(result, "alive", json_object_new_boolean(la_mcp_registry_alive(r)));
  json_object *peers = json_object_new_array(); json_object_object_add(result, "peers", peers);
  for (unsigned i = 0; i < r->count; ++i) {
    peer *p = &r->peers[i]; json_object *entry = json_object_new_object();
    json_object_object_add(entry, "server", json_object_new_string(p->id));
    json_object_object_add(entry, "invalidated", json_object_new_boolean(p->changed));
    json_object_object_add(entry, "notifications", json_object_new_uint64(p->notices));
    json_object_object_add(entry, "catalog_fresh", json_object_new_boolean(r->ready && metadata_fresh(p)));
    json_object_object_add(entry, "discovery_fresh", json_object_new_boolean(la_monotonic_ms() < p->discovery_expires));
    json_object *capabilities = json_object_new_object();
    json_object_object_add(capabilities, "tools", json_object_new_boolean(p->tool_capability));
    json_object_object_add(capabilities, "resources", json_object_new_boolean(p->resource_capability));
    json_object_object_add(capabilities, "prompts", json_object_new_boolean(p->prompt_capability));
    json_object_object_add(entry, "capabilities", capabilities);
    json_object_object_add(entry, "subscription", la_mcp_listen_info(p->client)); json_object_array_add(peers, entry);
  }
  return result;
}
json_object *la_mcp_registry_data_catalog(la_mcp_registry *r, la_error *e) {
  if (!r || !la_mcp_registry_ready(r)) { la_fail(e, "A ready explicit MCP profile is required"); return NULL; }
  json_object *result = json_object_new_object(), *servers = json_object_new_array();
  json_object_object_add(result, "schema", json_object_new_int(1));
  json_object_object_add(result, "generation", json_object_new_string(r->generation));
  json_object_object_add(result, "servers", servers);
  for (unsigned i = 0; i < r->count; ++i) {
    peer *p = &r->peers[i]; json_object *item = json_object_new_object();
    json_object_object_add(item, "id", json_object_new_string(p->id));
    json_object_object_add(item, "protocol", json_object_new_string(p->protocol));
    const char *fields[] = {"resources", "resourceTemplates", "prompts"};
    json_object *data[] = {p->resources, p->templates, p->prompts};
    for (unsigned j = 0; j < 3; ++j) {
      json_object *snapshot = copy(data[j], e);
      if (!snapshot) { json_object_put(item); json_object_put(result); return NULL; }
      json_object_object_add(item, fields[j], snapshot);
    }
    json_object_array_add(servers, item);
  }
  return result;
}
static peer *peer_find(la_mcp_registry *r, const char *id) {
  for (unsigned i = 0; r && id && i < r->count; ++i) if (!strcmp(r->peers[i].id, id)) return &r->peers[i];
  return NULL;
}
static json_object *prompt_find(peer *p, const char *name) {
  for (size_t i = 0; p && i < json_object_array_length(p->prompts); ++i) {
    json_object *descriptor = json_object_array_get_idx(p->prompts, i);
    if (!strcmp(la_string(descriptor, "name"), name)) return descriptor;
  }
  return NULL;
}
int la_mcp_registry_context_validate(la_mcp_registry *r, json_object *selection, la_error *e) {
  if (!r || !la_mcp_registry_ready(r)) { la_fail(e, "MCP context requires a ready explicit registry"); return -1; }
  if (la_mcp_selection_check(selection, e)) return -1;
  for (unsigned kind = 0; kind < 2; ++kind) {
    json_object *items = get(selection, kind ? "prompts" : "resources");
    for (size_t i = 0; items && i < json_object_array_length(items); ++i) {
      json_object *item = json_object_array_get_idx(items, i); peer *p = peer_find(r, la_string(item, "server"));
      if (!p || !(kind ? p->prompt_capability : p->resource_capability)) { la_fail(e, "Selected MCP peer/capability is unavailable"); return -1; }
      if (kind) {
        json_object *descriptor = prompt_find(p, la_string(item, "name")), *arguments = get(item, "arguments"), *empty = NULL;
        if (!arguments) arguments = empty = json_object_new_object();
        int rc = descriptor ? la_mcp_prompt_arguments(descriptor, arguments, e) : -1; json_object_put(empty);
        if (rc) { if (!descriptor) la_fail(e, "Selected MCP prompt is not in the admitted catalog"); return -1; }
      }
    }
  }
  return 0;
}
json_object *la_mcp_registry_context(la_mcp_registry *r, json_object *selection, la_tick tick, void *context, la_error *e) {
  if (la_mcp_registry_context_validate(r, selection, e)) return NULL;
  if (r->active || r->refreshing) { la_fail(e, "MCP context requires a quiescent owner"); return NULL; }
  ++r->active;
  unsigned timeout = 1;
  for (unsigned i = 0; i < r->count; ++i) if (r->peers[i].timeout > timeout) timeout = r->peers[i].timeout;
  int64_t deadline = la_monotonic_ms()+timeout; size_t bytes = 0;
  json_object *bundle = json_object_new_object(), *all = json_object_new_array();
  json_object_object_add(bundle, "schema", json_object_new_int(1));
  json_object_object_add(bundle, "generation", json_object_new_string(r->generation));
  json_object_object_add(bundle, "items", all);
  for (unsigned kind = 0; kind < 2; ++kind) {
    json_object *items = get(selection, kind ? "prompts" : "resources");
    for (size_t i = 0; items && i < json_object_array_length(items); ++i) {
      json_object *item = json_object_array_get_idx(items, i); peer *p = peer_find(r, la_string(item, "server"));
      if (tick && !tick(context)) { la_fail(e, "MCP context cancelled"); goto fail; }
      int64_t left = deadline-la_monotonic_ms();
      if (left <= 0 || !la_mcp_registry_ready(r)) { la_fail(e, "MCP context deadline or catalog admission changed"); goto fail; }
      json_object *params = json_object_new_object();
      const char *key = kind ? "name" : "uri"; json_object_object_add(params, key, json_object_get(get(item, key)));
      if (kind) json_object_object_add(params, "arguments", get(item, "arguments") ? json_object_get(get(item, "arguments")) : json_object_new_object());
      int64_t received = 0, expiry = 0; int scope = 0;
      json_object *result = kind ? NULL : read_cached(r, p, la_string(item, "uri"), &received, e);
      bool cached = result != NULL;
      if (!cached) {
        result = la_mcp_request(p->client, kind ? "prompts/get" : "resources/read", params,
          (unsigned)(left < p->timeout ? left : p->timeout), tick, context, e);
        received = la_monotonic_ms();
      }
      json_object_put(params);
      const char *type = la_string(result, "resultType");
      json_object *contents = get(result, kind ? "messages" : "contents");
      bool valid = result && (!type || !strcmp(type, "complete")) && la_mcp_registry_ready(r) &&
        json_object_is_type(contents, json_type_array) && json_object_array_length(contents) <= (kind ? 128u : 64u) &&
        (!kind || !has(result, "description") || text(get(result, "description"), 8192, true));
      for (size_t j = 0; valid && j < json_object_array_length(contents); ++j) {
        json_object *content = json_object_array_get_idx(contents, j);
        if (!kind) valid = la_mcp_data_resource(content);
        else {
          const char *role = la_string(content, "role");
          valid = role && (!strcmp(role, "user") || !strcmp(role, "assistant")) && la_mcp_data_content(get(content, "content"));
        }
      }
      if (valid && !kind && la_mcp_data_cache_hint(result, received, &expiry, &scope, e)) valid = false;
      size_t n = 0; if (result) (void)json_object_to_json_string_length(result, JSON_C_TO_STRING_PLAIN, &n);
      if (!valid || n > 1048576-bytes) {
        if (result) r->ready = false;
        json_object_put(result);
        if (!*e->text) la_fail(e, "MCP context response is incomplete, invalid, changed or over its aggregate bound");
        goto fail;
      }
      bytes += n;
      if (!kind && !cached) read_remember(r, p, la_string(item, "uri"), result, n, received, expiry);
      json_object *entry = copy(item, e);
      if (!entry) { json_object_put(result); goto fail; }
      json_object_object_add(entry, "kind", json_object_new_string(kind ? "prompt" : "resource"));
      json_object_object_add(entry, "protocol", json_object_new_string(p->protocol));
      json_object *observation = json_object_new_object();
      json_object_object_add(observation, "source", json_object_new_string(cached ? "owner_cache" : "peer"));
      json_object_object_add(observation, "age_ms", json_object_new_int64(la_monotonic_ms()-received));
      json_object_object_add(entry, "observation", observation);
      json_object_object_add(entry, "result", result);
      char hash[65];
      if (!json_hash(result, hash, e)) { json_object_put(entry); goto fail; }
      json_object_object_add(entry, "result_sha256", json_object_new_string(hash));
      json_object_array_add(all, entry);
    }
  }
  if ((tick && !tick(context)) || la_monotonic_ms() >= deadline || !la_mcp_registry_ready(r)) {
    la_fail(e, "MCP context cancelled, its deadline elapsed or catalog admission changed"); goto fail;
  }
  --r->active; return bundle;
fail:
  read_clear(r, NULL); --r->active; json_object_put(bundle); return NULL;
}
json_object *la_mcp_registry_catalog(la_mcp_registry *r, la_error *e) {
  if (!la_mcp_registry_ready(r)) { la_fail(e, "MCP catalog is unavailable"); return NULL; }
  json_object *catalog = json_object_new_array();
  for (unsigned i = 0; r && i < r->registered; ++i) {
    tool *t = &r->tools[i]; json_object *item = json_object_new_object(), *fn = json_object_new_object();
    json_object_object_add(item, "type", json_object_new_string("function"));
    json_object_object_add(fn, "name", json_object_new_string(t->alias));
    const char *description = la_string(t->descriptor, "description");
    json_object_object_add(fn, "description", json_object_new_string(description ? description : "Explicitly configured MCP tool."));
    json_object *schema = copy(get(t->descriptor, "inputSchema"), e);
    if (!schema) { json_object_put(fn); json_object_put(item); json_object_put(catalog); return NULL; }
    json_object_object_add(fn, "parameters", schema);
    json_object_object_add(item, "function", fn); json_object_array_add(catalog, item);
  }
  return catalog;
}
static bool result_valid(tool *t, json_object *result, la_error *e) {
  const char *type = la_string(result, "resultType");
  if (!result || (type && strcmp(type, "complete")) || (has(result, "isError") && !json_object_is_type(get(result, "isError"), json_type_boolean))) return false;
  json_object *content = get(result, "content");
  if (content && (!json_object_is_type(content, json_type_array) || json_object_array_length(content) > 256)) return false;
  if (!content && !has(result, "structuredContent")) return false;
  for (size_t i = 0; content && i < json_object_array_length(content); ++i) {
    if (!la_mcp_data_content(json_object_array_get_idx(content, i))) return false;
  }
  /* Tool execution errors need not conform to the success output schema. */
  if (t->output && !json_object_get_boolean(get(result, "isError")) &&
      (!has(result, "structuredContent") || la_schema_match(t->output, get(result, "structuredContent"), e))) return false;
  return true;
}
json_object *la_mcp_registry_execute(la_mcp_registry *r, const la_tool_context *context, const char *name, json_object *args, la_error *e) {
  tool *t = find(r, name);
  if (!t) { la_fail(e, "Unknown MCP alias"); return NULL; }
  peer *p = &r->peers[t->peer]; la_effect_class effect;
  json_object *result = NULL; la_mcp_phase phase = LA_MCP_NOT_SENT;
  int64_t left = context->deadline_ms ? context->deadline_ms-la_monotonic_ms() : p->timeout;
  if (left <= 0 || la_mcp_registry_validate(r, name, args, &effect, e)) {
    if (left <= 0) la_fail(e, "MCP tool deadline elapsed before dispatch");
  } else {
    json_object *params = json_object_new_object();
    json_object_object_add(params, "name", json_object_new_string(t->name));
    json_object_object_add(params, "arguments", json_object_get(args));
    ++r->active;
    result = la_mcp_request(p->client, "tools/call", params, (unsigned)(left < p->timeout ? left : p->timeout), context->tick, context->tick_context, e);
    --r->active;
    json_object_put(params); phase = la_mcp_last_phase(p->client);
    if (phase != LA_MCP_NOT_SENT) read_clear(r, NULL);
  }
  bool valid = result_valid(t, result, e), unknown = !valid && phase != LA_MCP_NOT_SENT;
  json_object *reply = json_object_new_object();
  json_object_object_add(reply, "source", json_object_new_string("mcp"));
  json_object_object_add(reply, "server", json_object_new_string(p->id));
  json_object_object_add(reply, "name", json_object_new_string(t->name));
  json_object_object_add(reply, "dispatch_sent", json_object_new_boolean(phase != LA_MCP_NOT_SENT));
  json_object_object_add(reply, "terminal_result_observed", json_object_new_boolean(phase == LA_MCP_TERMINAL));
  json_object_object_add(reply, "execution_started", phase == LA_MCP_NOT_SENT ? json_object_new_boolean(false) : NULL);
  json_object_object_add(reply, "outcome_unknown", json_object_new_boolean(unknown));
  json_object_object_add(reply, "execution_replayed", json_object_new_boolean(false));
  json_object_object_add(reply, "external_effect_verified", json_object_new_boolean(false));
  if (result) json_object_object_add(reply, "result", result);
  if (!valid) {
    r->ready = false; if (phase != LA_MCP_NOT_SENT) r->failed = true;
    json_object_object_add(reply, "error", json_object_new_string(!result ? *e->text ? e->text : "MCP request failed" : "MCP result is incomplete or violates its admitted contract"));
  }
  return reply;
}
int la_mcp_registry_close(la_mcp_registry **handle, la_store *store, la_tick tick, void *context, la_error *e) {
  if (!handle || !*handle) return 0;
  la_mcp_registry *r = *handle; r->ready = false; r->closing = true; bool retained = false;
  for (unsigned i = 0; i < r->count; ++i) if (r->peers[i].client) {
    peer *p = &r->peers[i]; la_mcp_retirement receipt; la_error error = {{0}};
    int rc = la_mcp_close(&p->client, tick, context, &receipt, &error);
    if (rc == 1) retained = true;
    else if (store) {
      json_object *event = json_object_new_object();
      json_object_object_add(event, "server", json_object_new_string(p->id));
      json_object_object_add(event, "remote", json_object_new_boolean(receipt.remote));
      json_object_object_add(event, "transport_closed", json_object_new_boolean(receipt.transport_closed));
      json_object_object_add(event, "exited", json_object_new_boolean(receipt.exited));
      json_object_object_add(event, "pid", json_object_new_int(receipt.pid));
      json_object_object_add(event, "exit_code", json_object_new_int(receipt.exit_code));
      json_object_object_add(event, "term_sent", json_object_new_boolean(receipt.term_sent));
      json_object_object_add(event, "force_sent", json_object_new_boolean(receipt.force_sent));
      json_object_object_add(event, "termination_expected", json_object_new_boolean(receipt.termination_expected));
      if (la_store_event(store, "mcp.retirement", NULL, event, &error)) rc = -1;
      json_object_put(event);
    }
    if (rc < 0) r->close_failed = true;
    if (rc) la_fail(e, "%s", error.text);
  }
  if (retained) return 1;
  bool failed = r->close_failed;
  read_clear(r, NULL);
  catalog_clear(r);
  for (unsigned i = 0; i < r->count; ++i) json_object_put(r->peers[i].watch_filter);
  json_object_put(r->profile); free(r); *handle = NULL; return failed ? -1 : 0;
}
