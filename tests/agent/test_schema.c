/* SPDX-License-Identifier: MIT */
#include "schema.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
static json_object *parse(const char *wire) {
  la_error e = {{0}}; json_object *o = la_json(wire, strlen(wire), &e); assert(o); return o;
}
static void check(const char *schema, const char *value, bool accepts) {
  la_error e = {{0}}; json_object *s = parse(schema), *v = value ? parse(value) : NULL;
  assert(!la_schema_check(s, &e));
  if ((la_schema_match(s, v, &e) == 0) != accepts) fprintf(stderr, "Schema mismatch: %s / %s: %s\n", schema, value ? value : "null", e.text);
  assert((la_schema_match(s, v, &e) == 0) == accepts);
  json_object_put(s); json_object_put(v);
}
int main(void) {
  check("true", "{}", true); check("false", "{}", false);
  check("{\"type\":\"null\"}", NULL, true); check("{\"type\":\"string\"}", NULL, false);
  check("{\"type\":[\"null\",\"string\"]}", "\"text\"", true);
  check("{\"type\":\"integer\"}", "1.0", true);
  check("{\"type\":\"integer\"}", "1.5", false);
  check("{\"type\":\"number\"}", "true", false);
  check("{\"type\":\"number\",\"exclusiveMinimum\":0,\"maximum\":2}", "2", true);
  check("{\"type\":\"number\",\"exclusiveMinimum\":0}", "0", false);
  check("{\"type\":\"number\",\"exclusiveMaximum\":2}", "2", false);
  check("{\"type\":\"integer\"}", "9007199254740992", false);
  check("{\"type\":\"integer\"}", "9007199254740992.0", false);
  check("{\"type\":\"string\",\"minLength\":1,\"maxLength\":1}", "\"\\ud83d\\ude00\"", true);
  check("{\"type\":\"string\",\"maxLength\":1}", "\"e\\u0301\"", false);
  check("{\"type\":\"object\",\"required\":[\"x\"]}", "{\"x\":null}", true);
  check("{\"type\":\"object\",\"required\":[\"x\"]}", "{}", false);
  check("{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"integer\"}},\"additionalProperties\":false}", "{\"x\":1}", true);
  check("{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"integer\"}},\"additionalProperties\":false}", "{\"other\":1}", false);
  check("{\"type\":\"object\",\"additionalProperties\":{\"type\":\"boolean\"}}", "{\"x\":true}", true);
  check("{\"type\":\"object\",\"minProperties\":1,\"maxProperties\":1}", "{}", false);
  check("{\"type\":\"array\",\"items\":false}", "[]", true);
  check("{\"type\":\"array\",\"items\":false}", "[null]", false);
  check("{\"type\":\"array\",\"minItems\":1,\"maxItems\":2,\"items\":{\"type\":\"string\"}}", "[\"a\"]", true);
  check("{\"type\":\"array\",\"items\":{\"type\":\"string\"}}", "[1]", false);
  check("{\"enum\":[{\"a\":1,\"b\":2}]}", "{\"b\":2.0,\"a\":1.0}", true);
  check("{\"const\":null}", NULL, true);
  check("{\"const\":1}", "1.0", true);
  check("{\"anyOf\":[{\"type\":\"string\"},{\"type\":\"boolean\"}]}", "true", true);
  check("{\"allOf\":[{\"type\":\"number\"},{\"minimum\":2}]}", "1", false);
  check("{\"oneOf\":[{\"type\":\"number\"},{\"type\":\"integer\"}]}", "1", false);
  check("{\"not\":{\"type\":\"string\"}}", "true", true);
  check("{\"type\":\"object\",\"default\":{\"x\":1}}", "{}", true);
  const char *bad[] = {"{\"type\":\"typo\"}", "{\"type\":[\"string\",\"string\"]}",
    "{\"properties\":[]}", "{\"required\":[\"x\",\"x\"]}", "{\"required\":[1]}",
    "{\"items\":[]}", "{\"minimum\":true}", "{\"exclusiveMaximum\":true}",
    "{\"maxLength\":-1}", "{\"maxItems\":5000}", "{\"enum\":[]}", "{\"enum\":[1,1.0]}",
    "{\"anyOf\":[]}", "{\"$ref\":\"#/x\"}", "{\"pattern\":\"x\"}",
    "{\"format\":\"uri\"}", "{\"$schema\":\"https://json-schema.org/draft-07/schema\"}"};
  for (size_t i = 0; i < sizeof(bad)/sizeof(bad[0]); ++i) {
    la_error e = {{0}}; json_object *s = parse(bad[i]); assert(la_schema_check(s, &e)); json_object_put(s);
  }
  la_error e = {{0}};
  json_object *s = json_object_new_object(), *v = json_object_new_double(INFINITY);
  assert(la_schema_match(s, v, &e)); json_object_put(v);
  json_object *child = s;
  for (unsigned i = 0; i < 20; ++i) {
    json_object *next = json_object_new_object(); json_object_object_add(child, "not", next); child = next;
  }
  assert(la_schema_check(s, &e)); json_object_put(s);
  puts("C schema profile: Unicode lengths, integer/number/null semantics, object/array rules, enum/const/composition, metadata/host bounds and unsupported vocabulary refusal passed.");
  return 0;
}
