/* SPDX-License-Identifier: MIT */
#include "mcp_headers.h"
#include "mcp_internal.h"
#include <openssl/crypto.h>
#include <openssl/evp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#define BINDINGS 32u
#define PATH_DEPTH 16u
typedef struct { char *name, *path[PATH_DEPTH]; unsigned depth; enum json_type type; } binding;
typedef struct { char *name; binding fields[BINDINGS]; unsigned count; } header_tool;
struct la_mcp_headers { header_tool tools[128]; unsigned count; };
static void tool_free(header_tool *t) {
  free(t->name);
  for (unsigned i = 0; i < t->count; ++i) {
    free(t->fields[i].name);
    for (unsigned j = 0; j < t->fields[i].depth; ++j) free(t->fields[i].path[j]);
  }
  memset(t, 0, sizeof(*t));
}
void la_mcp_headers_free(la_mcp_headers **h) {
  if (!h || !*h) return;
  for (unsigned i = 0; i < (*h)->count; ++i) tool_free(&(*h)->tools[i]);
  free(*h); *h = NULL;
}
void la_mcp_header_list_free(struct curl_slist *h) {
  for (struct curl_slist *p = h; p; p = p->next)
    if (!strncasecmp(p->data, "Authorization:", 14) || !strncasecmp(p->data, "Mcp-Session-Id:", 15))
      OPENSSL_cleanse(p->data, strlen(p->data));
  curl_slist_free_all(h);
}
int la_mcp_header_add(struct curl_slist **h, const char *key, const char *value, bool encode, la_error *e) {
  if (!h || !key || !value || strlen(key) > 128 || strlen(value) > 8192) goto invalid;
  bool plain = true; size_t n = strlen(value), total = 0;
  for (size_t i = 0; i < n; ++i) if ((unsigned char)value[i] < 32 || (unsigned char)value[i] > 126) plain = false;
  if (n && (value[0] == ' ' || value[n-1] == ' ' || value[0] == '\t' || value[n-1] == '\t')) plain = false;
  if (n >= 10 && !strncmp(value, "=?base64?", 9) && !strcmp(value+n-2, "?=")) plain = false;
  if (!plain && !encode) goto invalid;
  for (struct curl_slist *p = *h; p; p = p->next) total += strlen(p->data)+2;
  size_t encoded = plain ? n : 4*((n+2)/3)+11;
  if (total+strlen(key)+encoded+4 > 65536) goto invalid;
  char *line = malloc(strlen(key)+encoded+4);
  if (!line) goto invalid;
  size_t offset = (size_t)sprintf(line, "%s%s", key, plain && !n ? ";" : ": ");
  if (plain) memcpy(line+offset, value, n+1);
  else {
    memcpy(line+offset, "=?base64?", 9); offset += 9;
    int wrote = EVP_EncodeBlock((unsigned char *)line+offset, (const unsigned char *)value, (int)n);
    offset += (size_t)wrote; memcpy(line+offset, "?=", 3);
  }
  struct curl_slist *next = curl_slist_append(*h, line); OPENSSL_cleanse(line, strlen(line)); free(line);
  if (!next) goto invalid;
  *h = next; return 0;
invalid:
  la_fail(e, "MCP HTTP header exceeds its bound or cannot be encoded safely"); return -1;
}
static bool token(const char *s) {
  if (!s || !*s || strlen(s) > 64) return false;
  for (; *s; ++s) if (!((*s >= 'a' && *s <= 'z') || (*s >= 'A' && *s <= 'Z') ||
      (*s >= '0' && *s <= '9') || strchr("!#$%&'*+-.^_`|~", *s))) return false;
  return true;
}
static int walk(header_tool *tool, json_object *schema, const char **path, unsigned depth,
                  unsigned nesting, unsigned *nodes, bool reachable, la_error *e) {
  if (++*nodes > 2048 || nesting > 32 || depth > PATH_DEPTH) goto invalid;
  if (json_object_is_type(schema, json_type_boolean)) return 0;
  if (!json_object_is_type(schema, json_type_object)) goto invalid;
  json_object *marked = NULL;
  if (json_object_object_get_ex(schema, "x-mcp-header", &marked)) {
    const char *name = la_string(schema, "x-mcp-header"), *type = la_string(schema, "type");
    if (!reachable || !depth || !token(name) || !type ||
        (strcmp(type, "string") && strcmp(type, "integer") && strcmp(type, "boolean")) || tool->count == BINDINGS) goto invalid;
    for (unsigned i = 0; i < tool->count; ++i) if (!strcasecmp(tool->fields[i].name, name)) goto invalid;
    binding *b = &tool->fields[tool->count++];
    b->name = strdup(name); b->depth = depth;
    b->type = !strcmp(type, "string") ? json_type_string : !strcmp(type, "integer") ? json_type_int : json_type_boolean;
    if (!b->name) goto invalid;
    for (unsigned i = 0; i < depth; ++i) if (!(b->path[i] = strdup(path[i]))) goto invalid;
  }
  json_object *props = la_mcp_field(schema, "properties");
  if (props) {
    if (!json_object_is_type(props, json_type_object) || depth == PATH_DEPTH) goto invalid;
    json_object_object_foreach(props, key, child) {
      if (!*key || strlen(key) > 128) goto invalid;
      path[depth] = key;
      if (walk(tool, child, path, depth+1, nesting+1, nodes, reachable, e)) return -1;
    }
  }
  const char *maps[] = {"patternProperties", "$defs", "definitions", "dependentSchemas"};
  for (size_t i = 0; i < sizeof(maps)/sizeof(maps[0]); ++i) {
    json_object *map = la_mcp_field(schema, maps[i]); if (!map) continue;
    if (!json_object_is_type(map, json_type_object)) goto invalid;
    json_object_object_foreach(map, key, child) {
      (void)key; if (walk(tool, child, path, depth, nesting+1, nodes, false, e)) return -1;
    }
  }
  const char *children[] = {"items", "contains", "additionalProperties", "propertyNames", "unevaluatedProperties", "unevaluatedItems", "not", "if", "then", "else"};
  for (size_t i = 0; i < sizeof(children)/sizeof(children[0]); ++i) {
    json_object *child = la_mcp_field(schema, children[i]);
    if (child && walk(tool, child, path, depth, nesting+1, nodes, false, e)) return -1;
  }
  const char *arrays[] = {"anyOf", "oneOf", "allOf", "prefixItems"};
  for (size_t i = 0; i < sizeof(arrays)/sizeof(arrays[0]); ++i) {
    json_object *a = la_mcp_field(schema, arrays[i]); if (!a) continue;
    if (!json_object_is_type(a, json_type_array)) goto invalid;
    for (size_t j = 0; j < json_object_array_length(a); ++j)
      if (walk(tool, json_object_array_get_idx(a, j), path, depth, nesting+1, nodes, false, e)) return -1;
  }
  return 0;
invalid:
  la_fail(e, "MCP x-mcp-header annotation is invalid, ambiguous, unreachable or over its bound"); return -1;
}
int la_mcp_headers_bind(la_mcp_headers **handle, const char *name, json_object *schema, la_error *e) {
  if (!*handle) { *handle = calloc(1, sizeof(**handle)); if (!*handle) { la_fail(e, "Cannot allocate MCP header bindings"); return -1; } }
  la_mcp_headers *h = *handle; unsigned at = h->count;
  for (unsigned i = 0; i < h->count; ++i) if (!strcmp(h->tools[i].name, name)) { at = i; break; }
  header_tool next = {0}; const char *path[PATH_DEPTH]; unsigned nodes = 0;
  int rc = walk(&next, schema, path, 0, 0, &nodes, true, e);
  if (rc || !(next.name = strdup(name)) || (at == h->count && h->count == 128)) {
    tool_free(&next);
    if (at < h->count) { tool_free(&h->tools[at]); h->tools[at] = h->tools[--h->count]; memset(&h->tools[h->count], 0, sizeof(h->tools[0])); }
    if (!*e->text) la_fail(e, "MCP tool schema binding exceeds its capacity");
    return -1;
  }
  if (at < h->count) tool_free(&h->tools[at]); else ++h->count;
  h->tools[at] = next; return 0;
}
int la_mcp_headers_call(const la_mcp_headers *h, const char *name, json_object *args, struct curl_slist **headers, la_error *e) {
  const header_tool *tool = NULL;
  for (unsigned i = 0; h && i < h->count; ++i) if (!strcmp(h->tools[i].name, name)) { tool = &h->tools[i]; break; }
  if (!tool) { la_fail(e, "Bind the admitted MCP tool schema before HTTP tools/call"); return -1; }
  for (unsigned i = 0; i < tool->count; ++i) {
    const binding *b = &tool->fields[i]; json_object *value = args;
    for (unsigned j = 0; value && j < b->depth; ++j) value = la_mcp_field(value, b->path[j]);
    if (!value) continue;
    if (!json_object_is_type(value, b->type)) goto invalid;
    if (b->type == json_type_int && (json_object_get_int64(value) < -INT64_C(9007199254740991) ||
        json_object_get_int64(value) > INT64_C(9007199254740991))) goto invalid;
    const char *text = b->type == json_type_string ? json_object_get_string(value) : json_object_to_json_string_ext(value, JSON_C_TO_STRING_PLAIN);
    if (!text || (b->type == json_type_string && strlen(text) != (size_t)json_object_get_string_len(value))) goto invalid;
    char header[96]; snprintf(header, sizeof(header), "Mcp-Param-%s", b->name);
    if (la_mcp_header_add(headers, header, text, true, e)) return -1;
  }
  return 0;
invalid:
  la_fail(e, "MCP mirrored parameter is not the declared primitive or safe integer"); return -1;
}
