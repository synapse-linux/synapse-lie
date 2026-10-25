/* SPDX-License-Identifier: MIT */
/* Owned journal/HTTP fixture only; never a model provider or product selector. */
#include "observer.h"
#include <assert.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static json_object *field(json_object *v, const char *key) {
  json_object *out = NULL; json_object_object_get_ex(v, key, &out); return out;
}
static void print(json_object *v) {
  assert(v); puts(json_object_to_json_string_ext(v, JSON_C_TO_STRING_PLAIN)); fflush(stdout); json_object_put(v);
}
int main(int argc, char **argv) {
  assert(argc == 2);
  la_error e = {{0}}; sqlite3 *index = NULL;
  assert(!la_index_open(argv[1], &index, &e));
  char workspace[LA_ID_BYTES], id[LA_ID_BYTES], epoch[LA_ID_BYTES];
  assert(!la_workspace(index, "/tmp/observer-cpu-fixture", workspace, &e));
  assert(!la_session_create(argv[1], index, workspace, "observer fixture", "/tmp/observer-cpu-fixture", id, &e));
  la_store store; assert(!la_store_open(&store, argv[1], id, &e)); assert(!la_id(epoch, &e));
  assert(!la_store_state(&store, "running", epoch, &e));
  la_observer *observer = la_observer_open(&store, epoch, 0, &e);
  if (!observer) { fprintf(stderr, "%s\n", e.text); abort(); }
  print(la_observer_info(observer));
  char line[8192]; bool quit = false;
  while (!quit) {
    la_observer_poll(observer);
    struct pollfd input = {STDIN_FILENO, POLLIN, 0};
    if (poll(&input, 1, 5) <= 0) continue;
    if (!fgets(line, sizeof(line), stdin)) break;
    json_object *command = la_json(line, strlen(line), &e);
    const char *op = la_string(command, "op"); assert(op);
    if (!strcmp(op, "append")) {
      unsigned count = (unsigned)json_object_get_int64(field(command, "count"));
      unsigned bytes = (unsigned)json_object_get_int64(field(command, "bytes"));
      assert(count && count <= 6000 && bytes && bytes < LA_MESSAGE_LIMIT - 128 &&
             (uint64_t)count * bytes <= 128u * 1024u * 1024u);
      char *text = malloc((size_t)bytes + 1); assert(text);
      memset(text, 'x', bytes); text[bytes] = 0;
      json_object *data = json_object_new_object();
      json_object_object_add(data, "text", json_object_new_string(text));
      json_object_object_add(data, "operation", json_object_new_string("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"));
      free(text);
      for (unsigned i = 0; i < count; ++i)
        assert(!la_store_event(&store, "fixture.output", "cccccccccccccccccccccccccccccccc", data, &e));
      json_object_put(data);
    } else if (!strcmp(op, "begin")) assert(sqlite3_exec(store.db, "BEGIN IMMEDIATE", NULL, NULL, NULL) == SQLITE_OK);
    else if (!strcmp(op, "commit")) assert(sqlite3_exec(store.db, "COMMIT", NULL, NULL, NULL) == SQLITE_OK);
    else if (!strcmp(op, "rollback")) assert(sqlite3_exec(store.db, "ROLLBACK", NULL, NULL, NULL) == SQLITE_OK);
    else if (!strcmp(op, "rotate")) {
      la_observer_close(&observer); assert(!la_id(epoch, &e)); assert(!la_store_state(&store, "running", epoch, &e));
      observer = la_observer_open(&store, epoch, 0, &e); assert(observer);
    } else if (!strcmp(op, "quit")) quit = true;
    else assert(!strcmp(op, "info"));
    json_object_put(command);
    la_observer_poll(observer);
    print(la_observer_info(observer));
  }
  la_observer_close(&observer);
  la_store_close(&store); sqlite3_close(index);
  return 0;
}
