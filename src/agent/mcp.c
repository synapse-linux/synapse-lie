/* SPDX-License-Identifier: MIT */
#include "mcp_internal.h"
#include "mcp_data.h"
#include <stdlib.h>
#include <string.h>

#define JSON_ID_MAX UINT64_C(9007199254740991)
json_object *la_mcp_field(json_object *o, const char *key) { json_object *v = NULL; json_object_object_get_ex(o, key, &v); return v; }
static json_object *copy(json_object *o, la_error *e) {
  const char *s = json_object_to_json_string_ext(o, JSON_C_TO_STRING_PLAIN);
  return s ? la_json(s, strlen(s), e) : NULL;
}
static json_object *client_info(void) {
  json_object *o = json_object_new_object();
  json_object_object_add(o, "name", json_object_new_string("lie-agent"));
  json_object_object_add(o, "version", json_object_new_string(LA_VERSION)); return o;
}
static json_object *body(la_mcp *m, const char *method, json_object *params, bool notification, la_error *e) {
  if (m->next_id == JSON_ID_MAX) { la_fail(e, "MCP request ID space is exhausted"); return NULL; }
  json_object *p = copy(params, e); if (!p) return NULL;
  uint64_t id = notification ? 0 : ++m->next_id;
  json_object *o = json_object_new_object();
  json_object_object_add(o, "jsonrpc", json_object_new_string("2.0"));
  if (!notification) json_object_object_add(o, "id", json_object_new_uint64(id));
  json_object_object_add(o, "method", json_object_new_string(method));
  if (!notification) {
    json_object *meta = la_mcp_field(p, "_meta");
    if (meta && !json_object_is_type(meta, json_type_object)) { la_fail(e, "MCP metadata must be an object"); json_object_put(o); json_object_put(p); return NULL; }
    if (!meta) { meta = json_object_new_object(); json_object_object_add(p, "_meta", meta); }
    json_object_object_del(meta, "io.modelcontextprotocol/protocolVersion");
    json_object_object_del(meta, "io.modelcontextprotocol/clientInfo");
    json_object_object_del(meta, "io.modelcontextprotocol/clientCapabilities");
    json_object_object_add(meta, "progressToken", json_object_new_uint64(id));
    if (m->io.modern) {
      json_object_object_add(meta, "io.modelcontextprotocol/protocolVersion", json_object_new_string("2026-07-28"));
      json_object_object_add(meta, "io.modelcontextprotocol/clientInfo", client_info());
      json_object_object_add(meta, "io.modelcontextprotocol/clientCapabilities", json_object_new_object());
    }
  }
  json_object_object_add(o, "params", p); return o;
}
static json_object *rpc(la_mcp *m, const char *method, json_object *params, bool notification,
                          unsigned timeout, la_tick tick, void *context, la_error *e) {
  if (m && !m->io.busy) m->io.phase = LA_MCP_NOT_SENT;
  if (!m || m->io.poisoned || m->io.busy || !method || !*method || strlen(method) > 128 ||
      !json_object_is_type(params, json_type_object) || !timeout || timeout > 600000 || m->next_id == JSON_ID_MAX) {
    la_fail(e, "MCP admission is unavailable or invalid"); return NULL;
  }
  m->io.phase = LA_MCP_NOT_SENT; json_object_put(m->remote_error); m->remote_error = NULL;
  json_object *request = body(m, method, params, notification, e), *response = NULL, *result = NULL;
  if (!request) return NULL;
  if (m->io.exchange(&m->io, request, timeout, tick, context, &response, e)) goto done;
  if (notification) { result = json_object_new_object(); goto done; }
  json_object *error = la_mcp_field(response, "error"), *value = la_mcp_field(response, "result");
  if (error) {
    m->remote_error = json_object_get(error);
    /* Peer diagnostics can contain credentials/data. Keep the full object for
     * explicit inspection; ordinary diagnostics expose only its numeric code. */
    la_fail(e, "MCP peer returned JSON-RPC error %lld", (long long)json_object_get_int64(la_mcp_field(error, "code"))); goto done;
  }
  const char *type = la_string(value, "resultType");
  json_object *marker = NULL;
  if (!json_object_is_type(value, json_type_object) || (json_object_object_get_ex(value, "resultType", &marker) && !type) ||
      (m->io.modern && type && strcmp(type, "complete") && strcmp(type, "input_required"))) {
    m->io.poisoned = true; la_fail(e, "MCP response has an invalid result profile"); goto done;
  }
  result = json_object_get(value);
done:
  json_object_put(response); json_object_put(request); return result;
}
static bool supports(json_object *versions, const char *version) {
  if (!json_object_is_type(versions, json_type_array) || json_object_array_length(versions) > 16) return false;
  bool found = false;
  for (size_t i = 0; i < json_object_array_length(versions); ++i) {
    json_object *v = json_object_array_get_idx(versions, i);
    if (!json_object_is_type(v, json_type_string) || json_object_get_string_len(v) > 32 ||
        strlen(json_object_get_string(v)) != (size_t)json_object_get_string_len(v)) return false;
    if (!strcmp(json_object_get_string(v), version)) found = true;
  }
  return found;
}
static bool implementation(json_object *o) {
  const char *name = la_string(o, "name"), *version = la_string(o, "version");
  return json_object_is_type(o, json_type_object) && name && *name && strlen(name) <= 128 &&
    version && *version && strlen(version) <= 128;
}
static bool capabilities(json_object *o) {
  if (!json_object_is_type(o, json_type_object)) return false;
  const char *keys[] = {"tools", "resources", "prompts", "logging", "completions", "tasks", "experimental", "extensions"};
  for (size_t i = 0; i < sizeof(keys)/sizeof(keys[0]); ++i) {
    json_object *value = NULL;
    if (json_object_object_get_ex(o, keys[i], &value) && !json_object_is_type(value, json_type_object)) return false;
  }
  const char *kinds[] = {"tools", "resources", "prompts"};
  for (unsigned i = 0; i < 3; ++i) {
    json_object *value = NULL, *cap = la_mcp_field(o, kinds[i]);
    if (json_object_object_get_ex(cap, "listChanged", &value) && !json_object_is_type(value, json_type_boolean)) return false;
    if (i == 1 && json_object_object_get_ex(cap, "subscribe", &value) && !json_object_is_type(value, json_type_boolean)) return false;
  }
  return true;
}
static bool discovery_valid(json_object *info, int64_t received, la_error *e) {
  json_object *meta = la_mcp_field(info, "_meta"), *identity = NULL, *instructions = NULL;
  int scope; int64_t expiry;
  bool valid = supports(la_mcp_field(info, "supportedVersions"), "2026-07-28") &&
    capabilities(la_mcp_field(info, "capabilities")) &&
    (!meta || json_object_is_type(meta, json_type_object)) &&
    (!json_object_object_get_ex(meta, "io.modelcontextprotocol/serverInfo", &identity) || implementation(identity)) &&
    (!json_object_object_get_ex(info, "instructions", &instructions) || la_mcp_data_text(instructions, 16384, true)) &&
    (!la_string(info, "resultType") || !strcmp(la_string(info, "resultType"), "complete"));
  if (!valid) la_fail(e, "MCP discovery did not establish the supported modern profile");
  return valid && !la_mcp_data_cache_hint(info, received, &expiry, &scope, e);
}
json_object *la_mcp_discover(la_mcp *m, unsigned timeout, int64_t *received,
                              la_tick tick, void *context, la_error *e) {
  if (m && !m->io.busy) m->io.phase = LA_MCP_NOT_SENT;
  if (!received || !la_mcp_ready(m) || m->profile != LA_MCP_2026 || m->io.busy) {
    la_fail(e, "MCP discovery refresh requires an idle selected modern peer"); return NULL;
  }
  *received = 0;
  if (tick && !tick(context)) { la_fail(e, "MCP discovery refresh cancelled before dispatch"); return NULL; }
  json_object *params = json_object_new_object();
  json_object *info = rpc(m, "server/discover", params, false, timeout, tick, context, e);
  *received = la_monotonic_ms(); json_object_put(params);
  if (!info || !discovery_valid(info, *received, e)) { json_object_put(info); return NULL; }
  return info;
}
static bool modern_error(json_object *error) {
  json_object *code = la_mcp_field(error, "code");
  if (!json_object_is_type(code, json_type_int)) return false;
  int64_t value = json_object_get_int64(code); return value == -32020 || value == -32021 || value == -32022;
}
int la_mcp_negotiate(la_mcp *m, la_mcp_profile profile, la_tick tick, void *context, la_error *e) {
  json_object *params = json_object_new_object(), *info = NULL;
  if (profile != LA_MCP_2025) {
    m->io.modern = true; m->io.probing = profile == LA_MCP_AUTO;
    info = rpc(m, "server/discover", params, false, m->timeout, tick, context, e);
    m->info_received_ms = la_monotonic_ms();
    m->io.probing = false;
    if (info) {
      if (!discovery_valid(info, m->info_received_ms, e)) goto fail;
      m->profile = LA_MCP_2026; goto ready;
    }
    if (profile != LA_MCP_AUTO || m->io.poisoned || m->io.cancelled || modern_error(m->remote_error) ||
        (!m->remote_error && !m->io.timed_out && !m->io.legacy_probe)) goto fail;
  }
  m->io.modern = false;
  json_object_object_add(params, "protocolVersion", json_object_new_string("2025-11-25"));
  json_object_object_add(params, "capabilities", json_object_new_object());
  json_object_object_add(params, "clientInfo", client_info());
  info = rpc(m, "initialize", params, false, m->timeout, tick, context, e);
  m->info_received_ms = la_monotonic_ms();
  const char *version = la_string(info, "protocolVersion");
  if (!info || !version || strcmp(version, "2025-11-25") ||
      !capabilities(la_mcp_field(info, "capabilities")) || !implementation(la_mcp_field(info, "serverInfo"))) {
    if (info) la_fail(e, "MCP initialization returned an unsupported version or invalid capabilities");
    goto fail;
  }
  json_object *empty = json_object_new_object();
  json_object *ack = rpc(m, "notifications/initialized", empty, true, m->timeout, tick, context, e);
  json_object_put(empty); bool initialized = ack != NULL; json_object_put(ack);
  if (!initialized) goto fail;
  m->profile = LA_MCP_2025;
ready:
  if (m->io.poisoned) { la_fail(e, "MCP transport closed during negotiation"); goto fail; }
  m->ready = true; m->info = info; m->io.phase = LA_MCP_NOT_SENT;
  if (e) e->text[0] = 0;
  json_object_put(params); return 0;
fail:
  json_object_put(info); json_object_put(params); m->io.poisoned = true; return -1;
}
json_object *la_mcp_request(la_mcp *m, const char *method, json_object *params, unsigned timeout, la_tick tick, void *context, la_error *e) {
  if (m && !m->io.busy) { m->io.phase = LA_MCP_NOT_SENT; json_object_put(m->remote_error); m->remote_error = NULL; }
  if (!la_mcp_ready(m) || !method || !strcmp(method, "initialize") || !strcmp(method, "server/discover") ||
      !strncmp(method, "notifications/", 14)) { la_fail(e, "MCP request requires a ready negotiated client and an ordinary method"); return NULL; }
  return rpc(m, method, params, false, timeout, tick, context, e);
}
json_object *la_mcp_info(const la_mcp *m) {
  if (!m) return NULL;
  json_object *o = json_object_new_object();
  json_object_object_add(o, "protocol", m->profile == LA_MCP_AUTO ? NULL :
    json_object_new_string(m->profile == LA_MCP_2026 ? "2026-07-28" : "2025-11-25"));
  json_object_object_add(o, "ready", json_object_new_boolean(la_mcp_ready(m)));
  json_object_object_add(o, "received_ms", json_object_new_int64(m->info_received_ms));
  la_error ignored = {{0}}; json_object_object_add(o, "discovery", copy(m->info, &ignored)); return o;
}
json_object *la_mcp_remote_error(const la_mcp *m) { la_error ignored = {{0}}; return m && m->remote_error ? copy(m->remote_error, &ignored) : NULL; }
bool la_mcp_ready(const la_mcp *m) { return m && m->ready && !m->io.poisoned; }
bool la_mcp_busy(const la_mcp *m) { return m && m->io.busy; }
la_mcp_phase la_mcp_last_phase(const la_mcp *m) { return m ? m->io.phase : LA_MCP_NOT_SENT; }
int la_mcp_tool_schema(la_mcp *m, const char *name, json_object *schema, la_error *e) {
  if (!la_mcp_ready(m) || m->io.busy || !name || !*name || strlen(name) > 128 ||
      !json_object_is_type(schema, json_type_object)) { la_fail(e, "MCP schema binding requires an idle ready client and bounded tool identity"); return -1; }
  return m->io.tool_schema ? m->io.tool_schema(&m->io, name, schema, e) : 0;
}
static json_object *control(la_mcp *m, const char *method, json_object *params, unsigned timeout,
                              la_tick tick, void *context, la_error *e) {
  la_mcp_phase phase = m->io.phase;
  bool timed_out = m->io.timed_out, cancelled = m->io.cancelled;
  json_object *previous = json_object_get(m->remote_error);
  json_object *result = rpc(m, method, params, false, timeout, tick, context, e);
  if (!result && json_object_is_type(la_mcp_field(m->remote_error, "code"), json_type_int))
    m->io.subscription.error_code = json_object_get_int64(la_mcp_field(m->remote_error, "code"));
  json_object_put(m->remote_error); m->remote_error = previous;
  m->io.phase = phase; m->io.timed_out = timed_out; m->io.cancelled = cancelled; return result;
}
int la_mcp_poll(la_mcp *m, unsigned wait_ms, la_error *e) {
  if (!m || !m->ready || m->io.poisoned || m->io.busy || !m->io.poll || wait_ms > 50) {
    la_fail(e, "MCP notification poll requires an idle ready peer and at most 50 ms"); return -1;
  }
  la_mcp_phase phase = m->io.phase; m->io.busy = true;
  int rc = m->io.poll(&m->io, wait_ms, e);
  m->io.busy = false; m->io.phase = phase; return rc;
}
int la_mcp_unlisten(la_mcp *m, la_error *e) {
  if (!m || m->io.busy) { la_fail(e, "Return from the ordinary MCP request before stopping its subscription"); return -1; }
  la_mcp_subscription *s = &m->io.subscription; int rc = 0;
  if (!m->io.modern && la_mcp_ready(m)) {
    json_object *uris = la_mcp_field(s->accepted, "resourceSubscriptions");
    for (size_t i = 0; uris && i < json_object_array_length(uris); ++i) {
      json_object *params = json_object_new_object();
      json_object_object_add(params, "uri", json_object_get(json_object_array_get_idx(uris, i)));
      json_object *reply = control(m, "resources/unsubscribe", params, 100, NULL, NULL, e);
      if (!reply) rc = -1;
      json_object_put(reply); json_object_put(params);
    }
  }
  la_mcp_phase phase = m->io.phase; m->io.busy = true;
  if (m->io.listen_stop && m->io.listen_stop(&m->io, e)) rc = -1;
  m->io.busy = false; m->io.phase = phase;
  if (s->id) s->retired = s->id;
  s->id = 0; s->state = LA_MCP_WATCH_OFF;
  json_object_put(s->requested); json_object_put(s->accepted); s->requested = s->accepted = NULL;
  return rc;
}
int la_mcp_listen(la_mcp *m, json_object *notifications, unsigned timeout,
                    la_tick tick, void *context, la_error *e) {
  if (!la_mcp_ready(m) || m->io.busy || !m->io.listen_start || !m->io.poll || !timeout || timeout > 600000 ||
      m->io.subscription.state == LA_MCP_WATCH_ACTIVE || m->io.subscription.state == LA_MCP_WATCH_STARTING) {
    la_fail(e, "MCP subscription admission is unavailable or already active"); return -1;
  }
  if (la_mcp_subscription_filter(notifications, e)) return -1;
  if (la_mcp_unlisten(m, e)) return -1;
  la_mcp_subscription *s = &m->io.subscription;
  s->requested = copy(notifications, e); if (!s->requested) return -1;
  s->state = LA_MCP_WATCH_STARTING; s->error_code = 0;
  int64_t deadline = la_monotonic_ms()+timeout;
  json_object *request = NULL;
  if (m->io.modern) {
    json_object *params = json_object_new_object();
    json_object_object_add(params, "notifications", json_object_get(s->requested));
    request = body(m, "subscriptions/listen", params, false, e); json_object_put(params);
    if (!request) { s->state = LA_MCP_WATCH_FAILED; return -1; }
    s->id = json_object_get_uint64(la_mcp_field(request, "id"));
  } else {
    s->accepted = copy(notifications, e); if (!s->accepted) { s->state = LA_MCP_WATCH_FAILED; return -1; }
    json_object *uris = la_mcp_field(notifications, "resourceSubscriptions"), *accepted = json_object_new_array();
    json_object_object_add(s->accepted, "resourceSubscriptions", accepted);
    for (size_t i = 0; uris && i < json_object_array_length(uris); ++i) {
      int64_t left = deadline-la_monotonic_ms();
      json_object *params = json_object_new_object();
      json_object_object_add(params, "uri", json_object_get(json_object_array_get_idx(uris, i)));
      json_object *reply = left > 0 ? control(m, "resources/subscribe", params, (unsigned)left, tick, context, e) : NULL;
      json_object_put(params);
      if (!reply) {
        if (s->error_code == -32601) { s->state = LA_MCP_WATCH_UNSUPPORTED; e->text[0] = 0; return 0; }
        if (!*e->text) la_fail(e, "MCP legacy subscription deadline elapsed");
        s->state = LA_MCP_WATCH_FAILED; return -1;
      }
      json_object_put(reply); json_object_array_add(accepted, json_object_get(json_object_array_get_idx(uris, i)));
    }
  }
  int64_t left = deadline-la_monotonic_ms();
  if (left <= 0 || (tick && !tick(context))) {
    json_object_put(request); s->state = LA_MCP_WATCH_FAILED;
    la_fail(e, "MCP subscription acknowledgement cancelled or timed out"); return -1;
  }
  la_mcp_phase phase = m->io.phase; m->io.busy = true;
  int rc = m->io.listen_start(&m->io, request, (unsigned)left, e); json_object_put(request);
  while (!rc && s->state == LA_MCP_WATCH_STARTING) {
    left = deadline-la_monotonic_ms();
    if ((tick && !tick(context)) || left <= 0) {
      s->state = LA_MCP_WATCH_FAILED; la_fail(e, "MCP subscription acknowledgement cancelled or timed out"); rc = -1; break;
    }
    rc = m->io.poll(&m->io, left < 10 ? (unsigned)left : 10, e);
  }
  m->io.busy = false; m->io.phase = phase;
  if (rc || s->state == LA_MCP_WATCH_FAILED) {
    if (!*e->text) la_fail(e, "MCP subscription failed with error %lld", (long long)s->error_code);
    s->state = LA_MCP_WATCH_FAILED; return -1;
  }
  return 0;
}
const char *la_mcp_listen_state(const la_mcp *m) {
  const char *states[] = {"inactive", "starting", "active", "ended", "unsupported", "failed"};
  return m ? states[m->io.subscription.state] : "inactive";
}
json_object *la_mcp_listen_info(const la_mcp *m) {
  if (!m) return NULL;
  const la_mcp_subscription *s = &m->io.subscription; la_error ignored = {{0}};
  json_object *o = json_object_new_object();
  json_object_object_add(o, "state", json_object_new_string(la_mcp_listen_state(m)));
  json_object_object_add(o, "request_id", json_object_new_uint64(s->id));
  json_object_object_add(o, "legacy", json_object_new_boolean(!m->io.modern));
  json_object_object_add(o, "error_code", json_object_new_int64(s->error_code));
  json_object_object_add(o, "notifications", s->accepted ? copy(s->accepted, &ignored) : NULL); return o;
}
const char *la_mcp_diagnostics(const la_mcp *m, size_t *n, bool *truncated) {
  return m && m->io.diagnostics ? m->io.diagnostics(&m->io, n, truncated) : NULL;
}
int la_mcp_close(la_mcp **handle, la_tick tick, void *context, la_mcp_retirement *receipt, la_error *e) {
  if (receipt) *receipt = (la_mcp_retirement){.exit_code = -1};
  if (!handle || !*handle) return 0;
  la_mcp *m = *handle;
  if (m->io.busy) { la_fail(e, "MCP request must return before closing its transport"); return 1; }
  if (m->io.subscription.state != LA_MCP_WATCH_OFF) {
    la_error ignored = {{0}}; (void)la_mcp_unlisten(m, &ignored);
  }
  int rc = m->io.close(&m->io, tick, context, receipt, e);
  if (rc == 1) return rc;
  la_mcp_subscription_clear(&m->io.subscription);
  json_object_put(m->info); json_object_put(m->remote_error); free(m); *handle = NULL; return rc;
}
