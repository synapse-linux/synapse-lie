/* SPDX-License-Identifier: MIT */
/* CPU protocol driver. Its callback observes calls; it performs no file effect
 * and is not the product's journal/policy integration. */
#include "runner.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { unsigned ticks, cancel_after; json_object *calls; la_runner **runner; } fixture;
static json_object *get(json_object *o, const char *key) { json_object *v = NULL; json_object_object_get_ex(o, key, &v); return v; }
static bool tick(void *opaque) {
  fixture *f = opaque; ++f->ticks;
  return !f->cancel_after || f->ticks < f->cancel_after;
}
static json_object *dispatch(void *opaque, uint64_t call, const char *name, json_object *arguments, la_error *e) {
  (void)call;
  fixture *f = opaque;
  if (!strcmp(name, "deny")) { la_fail(e, "Fixture dispatch refused"); return NULL; }
  if (!strcmp(name, "reentrant")) {
    la_error ignored = {{0}}; json_object *params = json_object_new_object();
    assert(la_runner_close(f->runner, NULL, NULL, NULL, &ignored)); assert(*f->runner);
    assert(!la_runner_call(*f->runner, "hello", params, 100, NULL, NULL, NULL, NULL, &ignored));
    json_object_put(params);
  }
  json_object *result = json_object_new_object();
  json_object_object_add(result, "name", json_object_new_string(name));
  json_object_object_add(result, "arguments", json_object_get(arguments));
  json_object_object_add(result, "ordinal", json_object_new_int((int)json_object_array_length(f->calls)+1));
  json_object_array_add(f->calls, json_object_get(result)); return result;
}
int main(int argc, char **argv) {
  assert(argc == 7);
  FILE *input = fopen(argv[4], "rb"); assert(input);
  char *source = malloc(LA_MESSAGE_LIMIT+1); assert(source);
  size_t length = fread(source, 1, LA_MESSAGE_LIMIT+1, input); assert(length <= LA_MESSAGE_LIMIT && !ferror(input));
  assert(!fclose(input)); la_error e = {{0}};
  json_object *commands = la_json(source, length, &e); free(source);
  assert(json_object_is_type(commands, json_type_array));
  la_runner *runner = NULL; const char *args[] = {argv[1], argv[2], argv[3], NULL};
  json_object *output = json_object_new_object(), *responses = json_object_new_array(), *calls = json_object_new_array();
  fixture f = {.calls = calls, .runner = &runner};
  int spawned = la_runner_spawn(&runner, args, argv[6], &e);
  json_object_object_add(output, "spawned", json_object_new_boolean(!spawned));
  if (!spawned) {
    for (size_t i = 0; i < json_object_array_length(commands); ++i) {
      json_object *command = json_object_array_get_idx(commands, i);
      f.cancel_after = (unsigned)json_object_get_int(get(command, "cancel_after")); f.ticks = 0;
      json_object *response = la_runner_call(runner, la_string(command, "op"), get(command, "params"),
        (unsigned)strtoul(argv[5], NULL, 10), tick, &f,
        get(command, "no_dispatch") ? NULL : dispatch, &f, &e);
      if (!response) break;
      json_object_array_add(responses, response);
    }
    size_t bytes; bool truncated;
    const char *logs = la_runner_diagnostics(runner, &bytes, &truncated);
    json_object_object_add(output, "logs", json_object_new_string_len(logs, (int)bytes));
    json_object_object_add(output, "log_bytes", json_object_new_uint64(bytes));
    json_object_object_add(output, "logs_truncated", json_object_new_boolean(truncated));
    json_object_object_add(output, "last_phase", json_object_new_int(la_runner_last_phase(runner)));
    la_error close_error = {{0}};
    la_runner_retirement retirement;
    int closed = la_runner_close(&runner, tick, &f, &retirement, &close_error);
    if (closed < 0) fprintf(stderr, "Owned runner retirement failed: %s\n", close_error.text);
    assert(closed >= 0 && !runner && retirement.exited);
    json_object_object_add(output, "close_result", json_object_new_int(closed));
    json_object_object_add(output, "close_error", json_object_new_string(close_error.text));
    json_object_object_add(output, "exit_code", json_object_new_int(retirement.exit_code));
    json_object_object_add(output, "cleanup_completed", json_object_new_boolean(retirement.cleanup_completed));
  }
  json_object_object_add(output, "responses", responses);
  json_object_object_add(output, "calls", calls);
  json_object_object_add(output, "error", json_object_new_string(e.text));
  json_object_object_add(output, "closed", json_object_new_boolean(!runner));
  puts(json_object_to_json_string_ext(output, JSON_C_TO_STRING_PLAIN));
  json_object_put(output); json_object_put(commands); return 0;
}
