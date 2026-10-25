/* SPDX-License-Identifier: MIT */
#include "discovery.h"
#include "lie/text.h"
#include <arpa/inet.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static json_object *field(json_object *o, const char *key) {
  json_object *v = NULL; json_object_object_get_ex(o, key, &v); return v;
}
static bool text(const char *s, size_t maximum) {
  size_t n = s ? strlen(s) : 0;
  if (!n || n > maximum || !lie_utf8_valid(s, n, false)) return false;
  for (size_t i = 0; i < n; ++i)
    if ((unsigned char)s[i] < 32 || (unsigned char)s[i] == 127) return false;
  return true;
}
static bool environment_name(const char *s) {
  if (!s || !*s || strlen(s) > 255 ||
      !((*s >= 'a' && *s <= 'z') || (*s >= 'A' && *s <= 'Z') || *s == '_')) return false;
  return strspn(s, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_") == strlen(s);
}
static bool numeric_endpoint(const char *endpoint) {
  if (!endpoint || strncmp(endpoint, "http://", 7) || strlen(endpoint) >= 256) return false;
  const char *begin = endpoint + 7, *path = strchr(begin, '/');
  if (!path || strcmp(path, "/v1/chat/completions") || path - begin >= 128) return false;
  char authority[128], address[48], canonical[256];
  memcpy(authority, begin, (size_t)(path - begin)); authority[path - begin] = 0;
  char *port, *scope = NULL;
  bool ipv6 = authority[0] == '[';
  if (ipv6) {
    char *end = strchr(authority, ']');
    if (!end || end[1] != ':') return false;
    *end = 0; port = end + 2;
    char *zone = strchr(authority + 1, '%');
    if (zone) {
      if (strncmp(zone, "%25", 3)) return false;
      *zone = 0; scope = zone + 3;
      if (!*scope || strlen(scope) > 10 || strspn(scope, "0123456789") != strlen(scope) ||
          *scope == '0' || strtoull(scope, NULL, 10) > INT_MAX) return false;
    }
    struct in6_addr parsed;
    if (inet_pton(AF_INET6, authority + 1, &parsed) != 1 ||
        IN6_IS_ADDR_UNSPECIFIED(&parsed) || IN6_IS_ADDR_MULTICAST(&parsed) ||
        (!!scope != !!IN6_IS_ADDR_LINKLOCAL(&parsed)) ||
        !inet_ntop(AF_INET6, &parsed, address, sizeof(address))) return false;
  } else {
    port = strchr(authority, ':');
    if (!port) return false;
    *port++ = 0;
    struct in_addr parsed;
    if (inet_pton(AF_INET, authority, &parsed) != 1 ||
        !parsed.s_addr || ntohl(parsed.s_addr) == UINT32_MAX ||
        (ntohl(parsed.s_addr) & UINT32_C(0xf0000000)) == UINT32_C(0xe0000000) ||
        !inet_ntop(AF_INET, &parsed, address, sizeof(address))) return false;
  }
  if (!*port || *port == '0' || strlen(port) > 5 ||
      strspn(port, "0123456789") != strlen(port) || strtoul(port, NULL, 10) > 65535) return false;
  if (ipv6 && scope) snprintf(canonical, sizeof(canonical), "http://[%s%%25%s]:%s/v1/chat/completions", address, scope, port);
  else if (ipv6) snprintf(canonical, sizeof(canonical), "http://[%s]:%s/v1/chat/completions", address, port);
  else snprintf(canonical, sizeof(canonical), "http://%s:%s/v1/chat/completions", address, port);
  return !strcmp(endpoint, canonical);
}
static bool valid(const la_discovery_choice *c) {
  return c && strlen(c->peer_id) == 64 && strspn(c->peer_id, "0123456789abcdef") == 64 &&
    numeric_endpoint(c->endpoint) && text(c->model, 256) &&
    c->observed_ms > 0 && c->probed_ms >= c->observed_ms &&
    c->probed_ms <= INT64_C(9007199254740991);
}
int la_discovery_choice_match(const la_discovery_choice *c, const char *endpoint,
                               const char *model, const char *key_env, la_error *e) {
  if (!valid(c) || !endpoint || !model || !key_env || strcmp(endpoint, c->endpoint) ||
      strcmp(model, c->model) ||
      (c->credential_authorized ? !environment_name(key_env) : !!*key_env)) {
    la_fail(e, "Discovered connection does not match its saved endpoint, model or credential binding");
    return -1;
  }
  return 0;
}
json_object *la_discovery_choice_json(const la_discovery_choice *c) {
  if (!valid(c)) return NULL;
  json_object *o = json_object_new_object();
  json_object_object_add(o, "schema", json_object_new_int(1));
  json_object_object_add(o, "source", json_object_new_string("mdns"));
  json_object_object_add(o, "peer_id", json_object_new_string(c->peer_id));
  json_object_object_add(o, "endpoint", json_object_new_string(c->endpoint));
  json_object_object_add(o, "model", json_object_new_string(c->model));
  json_object_object_add(o, "observed_ms", json_object_new_int64(c->observed_ms));
  json_object_object_add(o, "probed_ms", json_object_new_int64(c->probed_ms));
  json_object_object_add(o, "scan_partial", json_object_new_boolean(c->partial));
  json_object_object_add(o, "credential_mode", json_object_new_string(c->credential_authorized ? "named_environment" : "none"));
  json_object_object_add(o, "identity_verified", json_object_new_boolean(false));
  json_object_object_add(o, "inference_qualified", json_object_new_boolean(false));
  return o;
}
int la_discovery_choice_load(json_object *o, la_discovery_choice *out, la_error *e) {
  if (!o || !out || !json_object_is_type(o, json_type_object) || json_object_object_length(o) != 11) goto invalid;
  la_discovery_choice c = {0};
  const char *keys[] = {"source", "peer_id", "endpoint", "model", "credential_mode"};
  for (unsigned i = 0; i < 5; ++i) {
    json_object *v = field(o, keys[i]);
    const char *s = la_string(o, keys[i]);
    if (!s || (size_t)json_object_get_string_len(v) != strlen(s)) goto invalid;
  }
  const char *id = la_string(o, "peer_id"), *endpoint = la_string(o, "endpoint"), *model = la_string(o, "model");
  const char *credential = la_string(o, "credential_mode");
  if (!json_object_is_type(field(o, "schema"), json_type_int) ||
      json_object_get_int64(field(o, "schema")) != 1 || strcmp(la_string(o, "source"), "mdns") ||
      strlen(id) >= sizeof(c.peer_id) || strlen(endpoint) >= sizeof(c.endpoint) || strlen(model) >= sizeof(c.model) ||
      (strcmp(credential, "none") && strcmp(credential, "named_environment"))) goto invalid;
  const char *booleans[] = {"scan_partial", "identity_verified", "inference_qualified"};
  for (unsigned i = 0; i < 3; ++i)
    if (!json_object_is_type(field(o, booleans[i]), json_type_boolean)) goto invalid;
  if (json_object_get_boolean(field(o, "identity_verified")) ||
      json_object_get_boolean(field(o, "inference_qualified")) ||
      !json_object_is_type(field(o, "observed_ms"), json_type_int) ||
      !json_object_is_type(field(o, "probed_ms"), json_type_int)) goto invalid;
  strcpy(c.peer_id, id); strcpy(c.endpoint, endpoint); strcpy(c.model, model);
  c.observed_ms = json_object_get_int64(field(o, "observed_ms"));
  c.probed_ms = json_object_get_int64(field(o, "probed_ms"));
  c.partial = json_object_get_boolean(field(o, "scan_partial"));
  c.credential_authorized = !strcmp(credential, "named_environment");
  if (!valid(&c)) goto invalid;
  *out = c; return 0;
invalid:
  la_fail(e, "Invalid saved discovery selection"); return -1;
}
int la_discovery_choose(const char *prefix, unsigned window, unsigned timeout,
                         const char *model, bool credential, la_discovery_choice *out, la_error *e) {
  if (!out || !text(model, 256)) { la_fail(e, "Discovery selection requires an explicit model"); return -1; }
  la_discovery *directory = la_discovery_open(NULL, e);
  if (!directory) return -1;
  json_object *snapshot = NULL, *probe = NULL;
  int rc = -1;
  if (la_discovery_scan(directory, window, e)) goto done;
  snapshot = la_discovery_snapshot(directory);
  probe = la_discovery_probe(directory, prefix, timeout, e);
  if (!probe) goto done;
  if (!json_object_is_type(field(probe, "ready"), json_type_boolean) ||
      !json_object_get_boolean(field(probe, "ready"))) {
    la_fail(e, "Selected server is not verified ready"); goto done;
  }
  if (!json_object_get_boolean(field(probe, "model_catalog_valid"))) {
    la_fail(e, "Selected server model catalog is unavailable or invalid"); goto done;
  }
  json_object *models = field(probe, "models"); bool found = false;
  for (size_t i = 0; i < json_object_array_length(models); ++i)
    if (!strcmp(json_object_get_string(json_object_array_get_idx(models, i)), model)) found = true;
  if (!found) { la_fail(e, "Requested model is absent from the selected server catalog"); goto done; }
  la_discovery_choice c = {0};
  snprintf(c.peer_id, sizeof(c.peer_id), "%s", la_string(probe, "peer_id"));
  snprintf(c.endpoint, sizeof(c.endpoint), "%s", la_string(probe, "chat_endpoint"));
  snprintf(c.model, sizeof(c.model), "%s", model);
  c.observed_ms = json_object_get_int64(field(snapshot, "finished_ms"));
  c.probed_ms = la_now_ms(); c.partial = json_object_get_boolean(field(snapshot, "partial"));
  c.credential_authorized = credential;
  if (!valid(&c)) { la_fail(e, "Selected discovery endpoint is invalid"); goto done; }
  *out = c; rc = 0;
done:
  json_object_put(snapshot); json_object_put(probe); la_discovery_close(&directory); return rc;
}
