/* SPDX-License-Identifier: MIT */
#include "mcp_internal.h"
#include "mcp_data.h"
#include <string.h>
static json_object *get(json_object *o, const char *key) { return la_mcp_field(o, key); }
static bool field_flag(const char *name) {
  return !strcmp(name, "toolsListChanged") || !strcmp(name, "resourcesListChanged") || !strcmp(name, "promptsListChanged");
}
int la_mcp_subscription_filter(json_object *o, la_error *e) {
  if (!json_object_is_type(o, json_type_object) || json_object_object_length(o) > 4) goto invalid;
  json_object_object_foreach(o, key, value) {
    if (field_flag(key)) { if (!json_object_is_type(value, json_type_boolean)) goto invalid; }
    else if (!strcmp(key, "resourceSubscriptions")) {
      if (!json_object_is_type(value, json_type_array) || json_object_array_length(value) > 32) goto invalid;
      for (size_t i = 0; i < json_object_array_length(value); ++i) {
        json_object *uri = json_object_array_get_idx(value, i); if (!la_mcp_data_uri(uri)) goto invalid;
        for (size_t j = 0; j < i; ++j) if (json_object_equal(uri, json_object_array_get_idx(value, j))) goto invalid;
      }
    } else goto invalid;
  }
  return 0;
invalid:
  la_fail(e, "MCP subscription filter has invalid flags, URIs or bounds"); return -1;
}
static bool subset(json_object *accepted, json_object *requested) {
  json_object_object_foreach(accepted, key, value) {
    json_object *wanted = get(requested, key);
    if (field_flag(key)) {
      if (json_object_get_boolean(value) && !json_object_get_boolean(wanted)) return false;
    } else for (size_t i = 0; i < json_object_array_length(value); ++i) {
      bool found = false;
      for (size_t j = 0; wanted && j < json_object_array_length(wanted); ++j)
        if (json_object_equal(json_object_array_get_idx(value, i), json_object_array_get_idx(wanted, j))) found = true;
      if (!found) return false;
    }
  }
  return true;
}
static bool allowed(la_mcp_subscription *s, const char *method, json_object *params) {
  const char *flag = !strcmp(method, "notifications/tools/list_changed") ? "toolsListChanged" :
    !strcmp(method, "notifications/resources/list_changed") ? "resourcesListChanged" :
    !strcmp(method, "notifications/prompts/list_changed") ? "promptsListChanged" : NULL;
  if (flag) return json_object_get_boolean(get(s->accepted, flag));
  if (!strcmp(method, "notifications/resources/updated")) {
    json_object *uris = get(s->accepted, "resourceSubscriptions"), *uri = get(params, "uri");
    if (!la_mcp_data_uri(uri)) return false;
    for (size_t i = 0; uris && i < json_object_array_length(uris); ++i)
      if (json_object_equal(uri, json_object_array_get_idx(uris, i))) return true;
  }
  return false;
}
int la_mcp_subscription_packet(la_mcp_transport *t, json_object *o, la_error *e) {
  la_mcp_subscription *s = &t->subscription;
  const char *method = la_string(o, "method"); json_object *params = get(o, "params"), *id = get(o, "id");
  json_object *meta = get(method ? params : get(o, "result"), "_meta"), *subid = get(meta, "io.modelcontextprotocol/subscriptionId");
  if (!t->modern) return 0;
  bool has_subid = false; json_object *ignored = NULL;
  bool has_id = json_object_object_get_ex(o, "id", &ignored), has_method = json_object_object_get_ex(o, "method", &ignored);
  if (meta) has_subid = json_object_object_get_ex(meta, "io.modelcontextprotocol/subscriptionId", &ignored);
  bool reply = !method && json_object_is_type(id, json_type_int) &&
    ((s->id && json_object_get_uint64(id) == s->id) || (s->retired && json_object_get_uint64(id) == s->retired));
  if (!has_subid && !reply && (!method || strcmp(method, "notifications/subscriptions/acknowledged"))) {
    if (s->state == LA_MCP_WATCH_ACTIVE && method &&
        (!strcmp(method, "notifications/tools/list_changed") || !strcmp(method, "notifications/resources/list_changed") ||
         !strcmp(method, "notifications/prompts/list_changed") || !strcmp(method, "notifications/resources/updated"))) goto invalid;
    return 0;
  }
  const char *rpc = la_string(o, "jsonrpc");
  if (!rpc || strcmp(rpc, "2.0") || (has_method && !method) || (method && (has_id || get(o, "result") || get(o, "error")))) goto invalid;
  if ((has_subid && (!json_object_is_type(subid, json_type_int) || json_object_get_int64(subid) <= 0)) ||
      (method && !json_object_is_type(params, json_type_object)) ||
      (!method && (!json_object_is_type(id, json_type_int) || (has_subid && json_object_get_uint64(id) != json_object_get_uint64(subid))))) goto invalid;
  uint64_t correlation = has_subid ? json_object_get_uint64(subid) : json_object_get_uint64(id);
  if (s->retired && correlation == s->retired) return 1;
  if (!s->id || correlation != s->id || (s->state != LA_MCP_WATCH_STARTING && s->state != LA_MCP_WATCH_ACTIVE)) goto invalid;
  if (!method) {
    json_object *error = get(o, "error"), *result = get(o, "result");
    if (error) {
      if (result || !json_object_is_type(get(error, "code"), json_type_int) || !la_string(error, "message") ||
          (s->state == LA_MCP_WATCH_ACTIVE && !has_subid)) goto invalid;
      s->error_code = json_object_get_int64(get(error, "code"));
      s->state = s->state == LA_MCP_WATCH_STARTING && s->error_code == -32601 ? LA_MCP_WATCH_UNSUPPORTED : LA_MCP_WATCH_FAILED; return 1;
    }
    const char *type = la_string(result, "resultType");
    if (s->state != LA_MCP_WATCH_ACTIVE || !has_subid || !json_object_is_type(result, json_type_object) ||
        (!type || strcmp(type, "complete")) || json_object_get_uint64(id) != s->id) goto invalid;
    s->state = LA_MCP_WATCH_ENDED; return 1;
  }
  if (!strcmp(method, "notifications/subscriptions/acknowledged")) {
    json_object *accepted = get(params, "notifications");
    if (s->state != LA_MCP_WATCH_STARTING || la_mcp_subscription_filter(accepted, e) || !subset(accepted, s->requested)) goto invalid;
    if (json_object_deep_copy(accepted, &s->accepted, NULL)) goto invalid;
    s->state = LA_MCP_WATCH_ACTIVE; return 1;
  }
  if (s->state != LA_MCP_WATCH_ACTIVE || !allowed(s, method, params)) goto invalid;
  if (t->notification && t->notification(t->notification_context, method, params, e)) {
    s->state = LA_MCP_WATCH_FAILED;
    if (!*e->text) la_fail(e, "MCP subscription observer refused the notification");
    return -1;
  }
  return 1;
invalid:
  s->state = LA_MCP_WATCH_FAILED;
  la_fail(e, "MCP subscription violates acknowledgement, correlation or its accepted filter"); return -1;
}
void la_mcp_subscription_clear(la_mcp_subscription *s) {
  json_object_put(s->requested); json_object_put(s->accepted); memset(s, 0, sizeof(*s));
}
