/* SPDX-License-Identifier: MIT */
/* Raw registry component oracle; product effects are tested separately. */
#include "mcp_registry.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct { la_mcp_registry *registry; bool reenter, attempted, cancel; } context;
static json_object *get(json_object *o, const char *key) { json_object *v = NULL; json_object_object_get_ex(o, key, &v); return v; }
static bool tick(void *opaque) {
  context *c = opaque; la_error e = {{0}};
  (void)la_mcp_registry_poll(c->registry, &e);
  if (c->reenter && !c->attempted) {
    c->attempted = true;
    assert(la_mcp_registry_refresh(c->registry, true, NULL, NULL, &e) == -1);
  }
  return !c->cancel;
}
static void output(context *c, const char *stage, int status, json_object *result, la_error *e) {
  json_object *o = json_object_new_object();
  json_object_object_add(o, "stage", json_object_new_string(stage));
  json_object_object_add(o, "status", json_object_new_int(status));
  json_object_object_add(o, "error", json_object_new_string(e->text));
  json_object_object_add(o, "result", result);
  json_object_object_add(o, "report", la_mcp_registry_report(c->registry, e));
  json_object_object_add(o, "status_view", la_mcp_registry_status(c->registry));
  if (c->registry && la_mcp_registry_ready(c->registry)) {
    json_object_object_add(o, "data", la_mcp_registry_data_catalog(c->registry, e));
    json_object_object_add(o, "tools", la_mcp_registry_catalog(c->registry, e));
  }
  puts(json_object_to_json_string_ext(o, JSON_C_TO_STRING_PLAIN)); fflush(stdout); json_object_put(o);
}
int main(int argc, char **argv) {
  assert(argc == 3); context c = {0}; la_error e = {{0}};
  int rc = la_mcp_registry_open(&c.registry, argv[1], argv[2], -1, NULL, tick, &c, &e);
  output(&c, "open", rc, NULL, &e);
  char *line = malloc(65537); assert(line);
  while (c.registry && fgets(line, 65537, stdin)) {
    json_object *o = la_json(line, strlen(line), &e); assert(o); e.text[0] = 0;
    const char *name = la_string(o, "call"); json_object *result = NULL;
    if (json_object_get_boolean(get(o, "close"))) {
      rc = la_mcp_registry_close(&c.registry, NULL, NULL, NULL, &e);
      output(&c, "close", rc, NULL, &e);
    } else {
      if (name) {
        c.reenter = json_object_get_boolean(get(o, "reenter")); c.attempted = false;
        la_tool_context t = {.workspace = argv[2], .tick = tick, .tick_context = &c};
        result = la_mcp_registry_execute(c.registry, &t, name, get(o, "arguments"), &e);
        if (c.reenter) assert(c.attempted);
        c.reenter = false; rc = result ? 0 : -1;
      } else if (get(o, "selection")) {
        c.cancel = json_object_get_boolean(get(o, "cancel"));
        c.reenter = json_object_get_boolean(get(o, "reenter")); c.attempted = false;
        result = la_mcp_registry_context(c.registry, get(o, "selection"), tick, &c, &e);
        if (c.reenter) assert(c.attempted);
        c.cancel = c.reenter = false; rc = result ? 0 : -1;
        if (result && json_object_get_boolean(get(o, "mutate_result"))) {
          json_object *entry = json_object_array_get_idx(get(result, "items"), 0);
          json_object *content = json_object_array_get_idx(get(get(entry, "result"), "contents"), 0);
          assert(content); json_object_object_add(content, "text", json_object_new_string("caller mutation"));
        }
      } else if (get(o, "refresh")) {
        c.cancel = json_object_get_boolean(get(o, "cancel"));
        rc = la_mcp_registry_refresh(c.registry, json_object_get_boolean(get(o, "refresh")), tick, &c, &e);
        c.cancel = false;
      }
      else rc = la_mcp_registry_poll(c.registry, &e);
      output(&c, "reply", rc, result, &e);
    }
    json_object_put(o);
  }
  while (c.registry) (void)la_mcp_registry_close(&c.registry, NULL, NULL, NULL, &e);
  free(line); return 0;
}
