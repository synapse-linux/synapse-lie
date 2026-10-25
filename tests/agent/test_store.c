/* SPDX-License-Identifier: MIT */
#include "store.h"
#include <assert.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static void clean_session(const char *root, const char *id) {
  char path[LA_PATH_LIMIT];
  const char *files[] = {"journal.sqlite", "owner.lock"};
  for (size_t i = 0; i < 2; ++i) {
    snprintf(path, sizeof(path), "%s/sessions/%s/%s", root, id, files[i]); assert(!unlink(path));
  }
  snprintf(path, sizeof(path), "%s/sessions/%s", root, id); assert(!rmdir(path));
}

static void clean(const char *root) {
  char path[LA_PATH_LIMIT];
  snprintf(path, sizeof(path), "%s/sessions", root); assert(!rmdir(path));
  snprintf(path, sizeof(path), "%s/index.sqlite", root); assert(!unlink(path));
  snprintf(path, sizeof(path), "%s/quota.sqlite", root); assert(!unlink(path));
  snprintf(path, sizeof(path), "%s/lifecycle.lock", root); assert(!unlink(path));
  assert(!rmdir(root));
}

int main(void) {
  char root[] = "/tmp/lie-agent-store-XXXXXX";
  assert(mkdtemp(root));
  la_error e = {{0}};
  sqlite3 *index = NULL;
  assert(!la_index_open(root, &index, &e));
  char workspace[LA_ID_BYTES], again[LA_ID_BYTES], id[LA_ID_BYTES];
  assert(!la_workspace(index, "/tmp/worktree-one", workspace, &e));
  assert(!la_workspace(index, "/tmp/worktree-one", again, &e));
  assert(!strcmp(workspace, again));
  assert(!la_workspace(index, "/tmp/worktree-two", again, &e));
  assert(strcmp(workspace, again));
  assert(!la_session_create(root, index, workspace, "parser review", "/tmp/worktree-one", id, &e));
  json_object *list = la_sessions(index, workspace, &e);
  assert(list && json_object_array_length(list) == 1); json_object_put(list);
  list = la_sessions(index, again, &e);
  assert(list && json_object_array_length(list) == 0); json_object_put(list);
  la_store s;
  assert(!la_store_open(&s, root, id, &e));
  la_store duplicate;
  assert(la_store_open(&duplicate, root, id, &e) == -1);
  char peer_id[LA_ID_BYTES];
  assert(!la_session_create(root, index, workspace, "competing session", "/tmp/worktree-one", peer_id, &e));
  la_store peer;
  assert(!la_store_open(&peer, root, peer_id, &e));
  assert(!la_store_state(&s, "running", "incarnation-one", &e));
  json_object *snapshot = la_store_snapshot(&s, &e);
  assert(snapshot && !strcmp(la_string(snapshot, "state"), "running")); json_object_put(snapshot);
  const char *literal = "{\"role\":\"user\",\"content\":\"Hello\"}";
  json_object *message = la_json(literal, strlen(literal), &e);
  assert(message && !la_store_event(&s, "message", "run-one", message, &e));
  assert(!la_effect_prepare(&s, "call-one", "run-one", message, &e));
  assert(la_effect_prepare(&s, "call-one", "run-one", message, &e) == -1);
  assert(!la_effect_dispatch(&s, "call-one", &e));
  assert(la_effect_dispatch(&s, "call-one", &e) == -1);
  assert(!la_effect_prepare(&peer, "competing", "peer-run", message, &e));
  assert(la_effect_dispatch(&peer, "competing", &e) == -1);
  assert(!la_effect_complete(&s, "call-one", message, &e));
  assert(la_effect_complete(&s, "call-one", message, &e) == -1);
  assert(!la_effect_dispatch(&peer, "competing", &e));
  assert(!la_effect_result_message(&peer, "competing", "peer-run", message, message, &e));
  list = la_store_history(&peer, &e);
  assert(list && json_object_array_length(list) == 1); json_object_put(list);
  la_store_close(&s);
  /* A killed child owns a durable dispatch without a result. Reopening must
   * report uncertainty, rather than making the operation eligible to retry. */
  pid_t child = fork(); assert(child >= 0);
  if (!child) {
    la_store owned;
    if (la_store_open(&owned, root, id, &e) ||
        la_effect_prepare(&owned, "interrupted", "run-two", message, &e) ||
        la_effect_dispatch(&owned, "interrupted", &e)) _exit(10);
    _exit(0);
  }
  int status;
  assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
  assert(!la_store_open(&s, root, id, &e));
  assert(!la_effect_recover(&s, &e));
  assert(!la_effect_prepare(&peer, "blocked-after-crash", "peer-run", message, &e));
  assert(la_effect_dispatch(&peer, "blocked-after-crash", &e) == -1);
  assert(la_effect_dispatch(&s, "interrupted", &e) == -1);
  assert(la_effect_complete(&s, "interrupted", message, &e) == -1);
  list = la_effect_pending(&s, &e);
  assert(list && json_object_array_length(list) == 1);
  assert(!strcmp(la_string(json_object_array_get_idx(list, 0), "state"), "outcome_unknown"));
  json_object_put(list);
  list = la_store_history(&s, &e);
  assert(list && json_object_array_length(list) == 1);
  assert(!strcmp(la_string(json_object_array_get_idx(list, 0), "content"), "Hello")); json_object_put(list);
  json_object_put(message);
  la_store_close(&s);
  la_store_close(&peer);
  sqlite3_close(index);
  assert(!la_json("{} {}", 5, &e));
  const char *duplicates = "{\"tool\":1,\"t\\u006fol\":2}";
  assert(!la_json(duplicates, strlen(duplicates), &e));
  const char *nul_key = "{\"x\\u0000y\":1}";
  assert(!la_json(nul_key, strlen(nul_key), &e));
  assert(!la_json("{\"a\":\"\xff\"}", 9, &e));
  assert(!la_json("{}\0", 3, &e));
  assert(!la_valid_id("../../outside"));
  char link_path[LA_PATH_LIMIT];
  snprintf(link_path, sizeof(link_path), "%s/link", root);
  assert(!symlink("/tmp", link_path));
  assert(la_private_dir(link_path, &e) == -1); assert(!unlink(link_path));
  clean_session(root, id); clean_session(root, peer_id); clean(root);
  puts("Agent storage: durable recovery, unique ownership and workspace isolation passed.");
  return 0;
}
