/* SPDX-License-Identifier: MIT */
#include "schema.h"
#include "lie/text.h"
#include <math.h>
#include <string.h>

#define SCHEMA_DEPTH 16u
#define SCHEMA_NODES 512u
#define VALUE_DEPTH 32u
#define VALUE_NODES 32768u
static json_object *get(json_object *o, const char *key) {
  json_object *v = NULL; json_object_object_get_ex(o, key, &v); return v;
}
static bool has(json_object *o, const char *key) { json_object *v; return json_object_object_get_ex(o, key, &v); }
static bool number(json_object *v) {
  return (json_object_is_type(v, json_type_int) || json_object_is_type(v, json_type_double)) && isfinite(json_object_get_double(v));
}
static bool text(json_object *v) {
  return json_object_is_type(v, json_type_string) &&
    lie_utf8_valid(json_object_get_string(v), (size_t)json_object_get_string_len(v), true);
}
static bool type_name(json_object *v) {
  const char *s = json_object_is_type(v, json_type_string) ? json_object_get_string(v) : NULL;
  return s && strlen(s) == (size_t)json_object_get_string_len(v) &&
    (!strcmp(s, "object") || !strcmp(s, "array") || !strcmp(s, "string") || !strcmp(s, "integer") ||
     !strcmp(s, "number") || !strcmp(s, "boolean") || !strcmp(s, "null"));
}
static bool value_ok(json_object *v, unsigned depth, unsigned *nodes) {
  if (depth > VALUE_DEPTH || ++*nodes > VALUE_NODES) return false;
  switch (json_object_get_type(v)) {
  case json_type_null: case json_type_boolean: return true;
  case json_type_int:
    return json_object_get_double(v) >= -9007199254740991.0 && json_object_get_double(v) <= 9007199254740991.0;
  case json_type_double: {
    double n = json_object_get_double(v);
    return isfinite(n) && (floor(n) != n || fabs(n) <= 9007199254740991.0);
  }
  case json_type_string: return text(v);
  case json_type_array:
    if (json_object_array_length(v) > 4096) return false;
    for (size_t i = 0; i < json_object_array_length(v); ++i)
      if (!value_ok(json_object_array_get_idx(v, i), depth+1, nodes)) return false;
    return true;
  case json_type_object:
    if (json_object_object_length(v) > 256) return false;
    json_object_object_foreach(v, key, child) {
      if (strlen(key) > 4095 || !lie_utf8_valid(key, strlen(key), false) || !value_ok(child, depth+1, nodes)) return false;
    }
    return true;
  }
  return false;
}
static bool equal(json_object *a, json_object *b, unsigned depth) {
  if (depth > VALUE_DEPTH) return false;
  if (number(a) && number(b)) return json_object_get_double(a) == json_object_get_double(b);
  if (json_object_get_type(a) != json_object_get_type(b)) return false;
  if (json_object_is_type(a, json_type_array)) {
    if (json_object_array_length(a) != json_object_array_length(b)) return false;
    for (size_t i = 0; i < json_object_array_length(a); ++i)
      if (!equal(json_object_array_get_idx(a, i), json_object_array_get_idx(b, i), depth+1)) return false;
    return true;
  }
  if (json_object_is_type(a, json_type_object)) {
    if (json_object_object_length(a) != json_object_object_length(b)) return false;
    json_object_object_foreach(a, key, child) {
      json_object *other = NULL;
      if (!json_object_object_get_ex(b, key, &other) || !equal(child, other, depth+1)) return false;
    }
    return true;
  }
  return json_object_equal(a, b);
}
static bool count_keyword(json_object *s, const char *key, uint64_t maximum) {
  json_object *v = get(s, key);
  return !has(s, key) || (json_object_is_type(v, json_type_int) && json_object_get_int64(v) >= 0 && json_object_get_uint64(v) <= maximum);
}
static bool supported(json_object *s, unsigned depth, unsigned *nodes) {
  if (depth > SCHEMA_DEPTH || ++*nodes > SCHEMA_NODES) return false;
  if (json_object_is_type(s, json_type_boolean)) return true;
  if (!json_object_is_type(s, json_type_object)) return false;
  static const char *const keywords[] = {"$schema", "type", "properties", "required", "additionalProperties", "items",
    "minItems", "maxItems", "minLength", "maxLength", "minProperties", "maxProperties", "minimum", "maximum",
    "exclusiveMinimum", "exclusiveMaximum", "enum", "const", "anyOf", "allOf", "oneOf", "not", "title", "description", "default", "examples"};
  json_object_object_foreach(s, key, child) {
    (void)child; bool found = false;
    for (size_t i = 0; i < sizeof(keywords)/sizeof(keywords[0]); ++i) if (!strcmp(key, keywords[i])) found = true;
    if (!found) return false;
  }
  if (has(s, "$schema") && (!la_string(s, "$schema") || strcmp(la_string(s, "$schema"), "https://json-schema.org/draft/2020-12/schema"))) return false;
  for (size_t i = 0; i < 2; ++i) {
    const char *key = i ? "description" : "title";
    if (has(s, key) && !text(get(s, key))) return false;
  }
  if (has(s, "examples") && !json_object_is_type(get(s, "examples"), json_type_array)) return false;
  if (has(s, "type")) {
    json_object *type = get(s, "type");
    if (json_object_is_type(type, json_type_array)) {
      size_t n = json_object_array_length(type); if (!n || n > 7) return false;
      for (size_t i = 0; i < n; ++i) {
        json_object *item = json_object_array_get_idx(type, i); if (!type_name(item)) return false;
        for (size_t j = 0; j < i; ++j) if (equal(item, json_object_array_get_idx(type, j), 0)) return false;
      }
    } else if (!type_name(type)) return false;
  }
  if (has(s, "properties")) {
    json_object *props = get(s, "properties");
    if (!json_object_is_type(props, json_type_object) || json_object_object_length(props) > 256) return false;
    json_object_object_foreach(props, key, child) { (void)key; if (!supported(child, depth+1, nodes)) return false; }
  }
  if (has(s, "required")) {
    json_object *required = get(s, "required");
    if (!json_object_is_type(required, json_type_array) || json_object_array_length(required) > 256) return false;
    for (size_t i = 0; i < json_object_array_length(required); ++i) {
      json_object *item = json_object_array_get_idx(required, i);
      if (!text(item) || memchr(json_object_get_string(item), 0, (size_t)json_object_get_string_len(item))) return false;
      for (size_t j = 0; j < i; ++j) if (equal(item, json_object_array_get_idx(required, j), 0)) return false;
    }
  }
  const char *const nested[] = {"items", "additionalProperties", "not"};
  for (size_t i = 0; i < 3; ++i) if (has(s, nested[i]) && !supported(get(s, nested[i]), depth+1, nodes)) return false;
  const char *const counts[] = {"minItems", "maxItems", "minLength", "maxLength", "minProperties", "maxProperties"};
  for (size_t i = 0; i < 6; ++i) if (!count_keyword(s, counts[i], i < 2 ? 4096 : i < 4 ? LA_MESSAGE_LIMIT : 256)) return false;
  const char *const bounds[] = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"};
  for (size_t i = 0; i < 4; ++i) if (has(s, bounds[i]) && !number(get(s, bounds[i]))) return false;
  if (has(s, "enum")) {
    json_object *values = get(s, "enum");
    if (!json_object_is_type(values, json_type_array) || !json_object_array_length(values) || json_object_array_length(values) > 64) return false;
    for (size_t i = 0; i < json_object_array_length(values); ++i)
      for (size_t j = 0; j < i; ++j) if (equal(json_object_array_get_idx(values, i), json_object_array_get_idx(values, j), 0)) return false;
  }
  const char *const compositions[] = {"anyOf", "allOf", "oneOf"};
  for (size_t i = 0; i < 3; ++i) if (has(s, compositions[i])) {
    json_object *list = get(s, compositions[i]);
    if (!json_object_is_type(list, json_type_array) || !json_object_array_length(list) || json_object_array_length(list) > 8) return false;
    for (size_t j = 0; j < json_object_array_length(list); ++j) if (!supported(json_object_array_get_idx(list, j), depth+1, nodes)) return false;
  }
  return true;
}
int la_schema_check(json_object *schema, la_error *e) {
  unsigned values = 0, nodes = 0;
  if (!value_ok(schema, 0, &values) || !supported(schema, 0, &nodes)) {
    la_fail(e, "Unsupported or invalid schema in %s", LA_SCHEMA_PROFILE); return -1;
  }
  return 0;
}
static bool is_type(const char *type, json_object *v) {
  if (!strcmp(type, "integer")) return number(v) && floor(json_object_get_double(v)) == json_object_get_double(v);
  if (!strcmp(type, "number")) return number(v);
  if (!strcmp(type, "null")) return !v;
  return (!strcmp(type, "object") && json_object_is_type(v, json_type_object)) ||
    (!strcmp(type, "array") && json_object_is_type(v, json_type_array)) ||
    (!strcmp(type, "string") && json_object_is_type(v, json_type_string)) ||
    (!strcmp(type, "boolean") && json_object_is_type(v, json_type_boolean));
}
static bool range(json_object *s, size_t n, const char *min, const char *max) {
  return (!has(s, min) || n >= json_object_get_uint64(get(s, min))) &&
    (!has(s, max) || n <= json_object_get_uint64(get(s, max)));
}
static bool matches(json_object *s, json_object *v, unsigned depth) {
  if (depth > SCHEMA_DEPTH) return false;
  if (json_object_is_type(s, json_type_boolean)) return json_object_get_boolean(s);
  if (has(s, "const") && !equal(get(s, "const"), v, 0)) return false;
  if (has(s, "enum")) {
    json_object *values = get(s, "enum"); bool found = false;
    for (size_t i = 0; i < json_object_array_length(values); ++i) if (equal(v, json_object_array_get_idx(values, i), 0)) found = true;
    if (!found) return false;
  }
  if (has(s, "type")) {
    json_object *type = get(s, "type"); bool found = false;
    if (json_object_is_type(type, json_type_array)) {
      for (size_t i = 0; i < json_object_array_length(type); ++i) if (is_type(json_object_get_string(json_object_array_get_idx(type, i)), v)) found = true;
    } else found = is_type(json_object_get_string(type), v);
    if (!found) return false;
  }
  const char *const comps[] = {"anyOf", "allOf", "oneOf"};
  for (size_t i = 0; i < 3; ++i) if (has(s, comps[i])) {
    json_object *list = get(s, comps[i]); size_t count = 0;
    for (size_t j = 0; j < json_object_array_length(list); ++j) count += matches(json_object_array_get_idx(list, j), v, depth+1);
    if ((i == 0 && !count) || (i == 1 && count != json_object_array_length(list)) || (i == 2 && count != 1)) return false;
  }
  if (has(s, "not") && matches(get(s, "not"), v, depth+1)) return false;
  if (json_object_is_type(v, json_type_object)) {
    if (!range(s, (size_t)json_object_object_length(v), "minProperties", "maxProperties")) return false;
    json_object *required = get(s, "required"), *props = get(s, "properties");
    for (size_t i = 0; required && i < json_object_array_length(required); ++i)
      if (!has(v, json_object_get_string(json_object_array_get_idx(required, i)))) return false;
    json_object_object_foreach(v, key, child) {
      if (has(props, key)) { if (!matches(get(props, key), child, depth+1)) return false; }
      else if (has(s, "additionalProperties") && !matches(get(s, "additionalProperties"), child, depth+1)) return false;
    }
  } else if (json_object_is_type(v, json_type_array)) {
    if (!range(s, json_object_array_length(v), "minItems", "maxItems")) return false;
    if (has(s, "items")) for (size_t i = 0; i < json_object_array_length(v); ++i)
      if (!matches(get(s, "items"), json_object_array_get_idx(v, i), depth+1)) return false;
  } else if (json_object_is_type(v, json_type_string)) {
    const unsigned char *bytes = (const unsigned char *)json_object_get_string(v); size_t n = 0;
    for (size_t i = 0; i < (size_t)json_object_get_string_len(v); ++i) if ((bytes[i] & 0xc0) != 0x80) ++n;
    if (!range(s, n, "minLength", "maxLength")) return false;
  } else if (number(v)) {
    double n = json_object_get_double(v);
    if ((has(s, "minimum") && n < json_object_get_double(get(s, "minimum"))) ||
        (has(s, "maximum") && n > json_object_get_double(get(s, "maximum"))) ||
        (has(s, "exclusiveMinimum") && n <= json_object_get_double(get(s, "exclusiveMinimum"))) ||
        (has(s, "exclusiveMaximum") && n >= json_object_get_double(get(s, "exclusiveMaximum")))) return false;
  }
  return true;
}
int la_schema_match(json_object *schema, json_object *instance, la_error *e) {
  unsigned nodes = 0;
  if (la_schema_check(schema, e)) return -1;
  if (!value_ok(instance, 0, &nodes) || !matches(schema, instance, 0)) {
    la_fail(e, "Arguments do not satisfy the declared tool schema or host bounds"); return -1;
  }
  return 0;
}
