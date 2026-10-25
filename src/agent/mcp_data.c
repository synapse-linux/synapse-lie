/* SPDX-License-Identifier: MIT */
#include "mcp_data.h"
#include <string.h>
static json_object *get(json_object *o, const char *key) { json_object *v = NULL; json_object_object_get_ex(o, key, &v); return v; }
static bool has(json_object *o, const char *key) { json_object *v = NULL; return json_object_object_get_ex(o, key, &v); }
bool la_mcp_data_text(json_object *o, size_t limit, bool empty) {
  return json_object_is_type(o, json_type_string) && (empty || json_object_get_string_len(o)) &&
    (size_t)json_object_get_string_len(o) <= limit && strlen(json_object_get_string(o)) == (size_t)json_object_get_string_len(o);
}
static bool scheme(const char *s) {
  if (!s || !((*s >= 'a' && *s <= 'z') || (*s >= 'A' && *s <= 'Z'))) return false;
  for (++s; *s && *s != ':'; ++s)
    if (!((*s >= 'a' && *s <= 'z') || (*s >= 'A' && *s <= 'Z') || (*s >= '0' && *s <= '9') || *s == '+' || *s == '-' || *s == '.')) return false;
  return *s == ':';
}
bool la_mcp_data_uri(json_object *o) {
  if (!la_mcp_data_text(o, 4095, false) || !scheme(json_object_get_string(o))) return false;
  for (const unsigned char *c = (const unsigned char *)json_object_get_string(o); *c; ++c) if (*c <= 32 || *c == 127) return false;
  return true;
}
static int digit(unsigned char c) {
  if (c >= 'A' && c <= 'Z') return c-'A';
  if (c >= 'a' && c <= 'z') return c-'a'+26;
  if (c >= '0' && c <= '9') return c-'0'+52;
  return c == '+' ? 62 : c == '/' ? 63 : -1;
}
static bool base64(json_object *o) {
  if (!la_mcp_data_text(o, LA_MCP_FRAME_LIMIT, true)) return false;
  const char *s = json_object_get_string(o); size_t n = (size_t)json_object_get_string_len(o), padding = 0;
  if (n % 4) return false;
  if (!n) return true;
  if (s[n-1] == '=') ++padding;
  if (s[n-2] == '=') ++padding;
  for (size_t i = 0; i < n-padding; ++i) if (digit((unsigned char)s[i]) < 0) return false;
  int last = digit((unsigned char)s[n-padding-1]);
  return last >= 0 && (padding != 1 || !(last & 3)) && (padding != 2 || !(last & 15));
}
static bool mime(json_object *o) {
  if (!la_mcp_data_text(o, 256, false) || !strchr(json_object_get_string(o), '/')) return false;
  for (const unsigned char *c = (const unsigned char *)json_object_get_string(o); *c; ++c) if (*c < 32 || *c == 127) return false;
  return true;
}
bool la_mcp_data_resource(json_object *o) {
  if (!json_object_is_type(o, json_type_object) || !la_mcp_data_uri(get(o, "uri")) || (has(o, "mimeType") && !mime(get(o, "mimeType")))) return false;
  bool text = has(o, "text"), blob = has(o, "blob");
  return text != blob && (text ? la_mcp_data_text(get(o, "text"), LA_MCP_FRAME_LIMIT, true) : base64(get(o, "blob")));
}
bool la_mcp_data_content(json_object *o) {
  const char *type = la_string(o, "type");
  if (!json_object_is_type(o, json_type_object) || !type) return false;
  if (!strcmp(type, "text")) return la_mcp_data_text(get(o, "text"), LA_MCP_FRAME_LIMIT, true);
  if (!strcmp(type, "image") || !strcmp(type, "audio")) return base64(get(o, "data")) && mime(get(o, "mimeType"));
  if (!strcmp(type, "resource")) return la_mcp_data_resource(get(o, "resource"));
  if (!strcmp(type, "resource_link")) return la_mcp_data_uri(get(o, "uri")) && la_mcp_data_text(get(o, "name"), 4095, false) && (!has(o, "mimeType") || mime(get(o, "mimeType")));
  return false;
}
bool la_mcp_data_descriptor(json_object *o, const char *kind) {
  if (!json_object_is_type(o, json_type_object) || !la_mcp_data_text(get(o, "name"), 128, false) ||
      (has(o, "description") && !la_mcp_data_text(get(o, "description"), 8192, true)) ||
      (has(o, "title") && !la_mcp_data_text(get(o, "title"), 1024, true))) return false;
  if (!strcmp(kind, "resource")) return la_mcp_data_uri(get(o, "uri")) && (!has(o, "mimeType") || mime(get(o, "mimeType")));
  if (!strcmp(kind, "template")) return la_mcp_data_text(get(o, "uriTemplate"), 4095, false) && scheme(la_string(o, "uriTemplate")) && (!has(o, "mimeType") || mime(get(o, "mimeType")));
  if (strcmp(kind, "prompt")) return false;
  json_object *args = get(o, "arguments");
  if (has(o, "arguments") && (!json_object_is_type(args, json_type_array) || json_object_array_length(args) > 32)) return false;
  for (size_t i = 0; args && i < json_object_array_length(args); ++i) {
    json_object *arg = json_object_array_get_idx(args, i);
    if (!la_mcp_data_text(get(arg, "name"), 128, false) ||
        (has(arg, "description") && !la_mcp_data_text(get(arg, "description"), 8192, true)) ||
        (has(arg, "required") && !json_object_is_type(get(arg, "required"), json_type_boolean))) return false;
    for (size_t j = 0; j < i; ++j) if (!strcmp(la_string(arg, "name"), la_string(json_object_array_get_idx(args, j), "name"))) return false;
  }
  return true;
}
int la_mcp_prompt_arguments(json_object *descriptor, json_object *arguments, la_error *e) {
  if (!json_object_is_type(arguments, json_type_object) || json_object_object_length(arguments) > 32) goto invalid;
  json_object *declared = get(descriptor, "arguments");
  for (size_t i = 0; declared && i < json_object_array_length(declared); ++i) {
    json_object *arg = json_object_array_get_idx(declared, i);
    if (json_object_get_boolean(get(arg, "required")) && !has(arguments, la_string(arg, "name"))) goto invalid;
  }
  json_object_object_foreach(arguments, key, value) {
    if (!la_mcp_data_text(value, 32768, true)) goto invalid;
    bool found = false;
    for (size_t i = 0; declared && i < json_object_array_length(declared); ++i)
      if (!strcmp(key, la_string(json_object_array_get_idx(declared, i), "name"))) found = true;
    if (!found) goto invalid;
  }
  return 0;
invalid:
  la_fail(e, "MCP prompt arguments must match declared names, required fields and bounded strings"); return -1;
}
int la_mcp_data_cache_hint(json_object *result, int64_t received, int64_t *expiry, int *scope, la_error *e) {
  json_object *ttl = get(result, "ttlMs"), *visibility = get(result, "cacheScope");
  const char *name = la_string(result, "cacheScope");
  if ((has(result, "ttlMs") && !json_object_is_type(ttl, json_type_int)) ||
      (has(result, "cacheScope") && (!la_mcp_data_text(visibility, 7, false) ||
        (strcmp(name, "private") && strcmp(name, "public"))))) {
    la_fail(e, "MCP caching hints have invalid types"); return -1;
  }
  *scope = name && !strcmp(name, "public") ? 1 : 0;
  int64_t duration = ttl ? json_object_get_int64(ttl) : 0;
  if (duration < 0) duration = 0;
  *expiry = duration > INT64_MAX-received ? INT64_MAX : received+duration;
  return 0;
}
int la_mcp_selection_check(json_object *selection, la_error *e) {
  size_t bytes = 0;
  if (selection) (void)json_object_to_json_string_length(selection, JSON_C_TO_STRING_PLAIN, &bytes);
  if (!json_object_is_type(selection, json_type_object) || !json_object_is_type(get(selection, "schema"), json_type_int) ||
      json_object_get_int64(get(selection, "schema")) != 1 || bytes > 65536) goto invalid;
  json_object_object_foreach(selection, key, value) {
    (void)value; if (strcmp(key, "schema") && strcmp(key, "resources") && strcmp(key, "prompts")) goto invalid;
  }
  size_t count = 0;
  for (unsigned kind = 0; kind < 2; ++kind) {
    const char *key = kind ? "prompts" : "resources"; json_object *items = get(selection, key);
    if (!has(selection, key)) continue;
    if (!json_object_is_type(items, json_type_array) || json_object_array_length(items) > 8) goto invalid;
    count += json_object_array_length(items);
    for (size_t i = 0; i < json_object_array_length(items); ++i) {
      json_object *item = json_object_array_get_idx(items, i);
      if (!json_object_is_type(item, json_type_object) || !la_mcp_data_text(get(item, "server"), 64, false) ||
          (kind ? !la_mcp_data_text(get(item, "name"), 128, false) ||
            (has(item, "arguments") && !json_object_is_type(get(item, "arguments"), json_type_object)) : !la_mcp_data_uri(get(item, "uri")))) goto invalid;
      json_object_object_foreach(item, field, value) {
        (void)value;
        if (strcmp(field, "server") && (kind ? strcmp(field, "name") && strcmp(field, "arguments") : strcmp(field, "uri"))) goto invalid;
      }
    }
  }
  if (count) return 0;
invalid:
  la_fail(e, "MCP selection requires schema 1 and up to eight explicit resources and eight prompts"); return -1;
}
