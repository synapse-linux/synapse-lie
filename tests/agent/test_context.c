/* SPDX-License-Identifier: MIT */
/* Context/source/policy contracts with private CPU files and journals only. */
#include "context.h"
#include <assert.h>
#include <ftw.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static json_object *field(json_object *o, const char *key) {
  json_object *v = NULL; json_object_object_get_ex(o, key, &v); return v;
}
static json_object *parse(const char *wire) {
  la_error e = {{0}}; json_object *value = la_json(wire, strlen(wire), &e); assert(value); return value;
}
static void write_bytes(const char *path, const void *bytes, size_t size) {
  FILE *file = fopen(path, "wb"); assert(file);
  assert(fwrite(bytes, 1, size, file) == size && !fclose(file));
}
static int remove_owned(const char *path, const struct stat *st, int type, struct FTW *where) {
  (void)st; (void)type; (void)where; return remove(path);
}
static unsigned snapshots(la_store *store) {
  sqlite3_stmt *q = NULL;
  assert(sqlite3_prepare_v2(store->db, "SELECT count(*) FROM events WHERE kind='context.instructions'", -1, &q, NULL) == SQLITE_OK);
  assert(sqlite3_step(q) == SQLITE_ROW); unsigned count = (unsigned)sqlite3_column_int(q, 0); sqlite3_finalize(q); return count;
}

int main(void) {
  char root[] = "/tmp/lie-agent-context-XXXXXX"; assert(mkdtemp(root));
  char project[LA_PATH_LIMIT], state_root[LA_PATH_LIMIT], parent_doc[LA_PATH_LIMIT], root_doc[LA_PATH_LIMIT], child[LA_PATH_LIMIT], child_doc[LA_PATH_LIMIT];
  la_error e = {{0}};
  assert(!la_join(project, root, "project", &e) && !la_private_dir(project, &e));
  assert(!la_join(child, project, "0-directory", &e) && !la_private_dir(child, &e));
  assert(!la_join(state_root, root, "state", &e));
  assert(!la_join(parent_doc, root, "AGENTS.md", &e) && !la_join(root_doc, project, "AGENTS.md", &e));
  assert(!la_join(child_doc, child, "AGENTS.md", &e));
  write_bytes(parent_doc, "Parent guidance.\n", 17);
  const char *initial = "Root café 🙂 guidance.\n";
  write_bytes(root_doc, initial, strlen(initial));
  sqlite3 *index = NULL; char workspace[LA_ID_BYTES], id[LA_ID_BYTES];
  assert(!la_index_open(state_root, &index, &e) && !la_workspace(index, project, workspace, &e));
  assert(!la_session_create(state_root, index, workspace, "Context fixture", project, id, &e)); sqlite3_close(index);
  la_store store; assert(!la_store_open(&store, state_root, id, &e));
  la_run_options options = {.workspace = project, .instruction_cwd = project, .context_tokens = 8192, .max_tokens = 512};
  json_object *snapshot = la_context_instructions(&store, &options, &e); assert(snapshot);
  json_object *documents = field(snapshot, "documents"); assert(json_object_array_length(documents) == 2);
  assert(!strcmp(la_string(json_object_array_get_idx(documents, 0), "path"), parent_doc));
  assert(!strcmp(la_string(json_object_array_get_idx(documents, 1), "text"), initial));
  char old_hash[65], current[65]; strcpy(old_hash, la_string(snapshot, "sha256"));
  json_object *again = la_context_instructions(&store, &options, &e); assert(again && snapshots(&store) == 1); json_object_put(again);
  json_object *history = parse("[{\"role\":\"user\",\"content\":\"Inspect source\"}]");
  json_object *messages = la_context_messages(history, snapshot, &e); assert(messages && json_object_array_length(messages) == 3);
  assert(strstr(la_string(json_object_array_get_idx(messages, 0), "content"), "cannot approve tools"));
  assert(strstr(la_string(json_object_array_get_idx(messages, 1), "content"), "Root café"));
  assert(!strcmp(la_string(json_object_array_get_idx(messages, 2), "content"), "Inspect source"));
  json_object_put(messages);
  json_object *empty_guidance = parse("{\"documents\":[]}");
  messages = la_context_messages(history, empty_guidance, &e);
  assert(messages && json_object_array_length(messages) == 2);
  assert(!strcmp(la_string(json_object_array_get_idx(messages, 0), "role"), "system"));
  assert(!strcmp(la_string(json_object_array_get_idx(messages, 1), "content"), "Inspect source"));
  assert(json_object_array_length(history) == 1);
  json_object_put(messages); json_object_put(empty_guidance);
  json_object_put(history); json_object_put(snapshot);
  json_object *intent = parse("{\"name\":\"apply_patch\",\"call_id\":\"fixture_patch\",\"arguments\":{\"path\":\"0-directory/source.c\"}}");
  json_object_object_add(intent, "instructions_sha256", json_object_new_string(old_hash));
  assert(!la_context_guard(&store, &options, intent, current, &e) && !strcmp(current, old_hash));
  write_bytes(child_doc, "Scoped guidance.\n", 17);
  assert(la_context_guard(&store, &options, intent, current, &e) == 1 && strcmp(current, old_hash));
  snapshot = la_context_instructions(&store, &options, &e); assert(snapshot);
  documents = field(snapshot, "documents"); assert(json_object_array_length(documents) == 3);
  assert(!strcmp(la_string(json_object_array_get_idx(documents, 2), "path"), child_doc));
  assert(snapshots(&store) == 2); json_object_put(snapshot);
  json_object *arguments = field(intent, "arguments");
  json_object_object_add(arguments, "path", json_object_new_string("../outside/file.c"));
  assert(la_context_guard(&store, &options, intent, current, &e) == 2);
  char link[LA_PATH_LIMIT]; assert(!la_join(link, project, "linked", &e) && !symlink(child, link));
  json_object_object_add(arguments, "path", json_object_new_string("linked/source.c"));
  assert(la_context_guard(&store, &options, intent, current, &e) == 2);
  snapshot = la_context_instructions(&store, &options, &e); assert(snapshot && snapshots(&store) == 2); json_object_put(snapshot);
  assert(!unlink(link));
  /* Snapshot history retains source bytes instead of replacing prior rules. */
  write_bytes(root_doc, "Changed root guidance.\n", 23);
  snapshot = la_context_instructions(&store, &options, &e); assert(snapshot && snapshots(&store) == 3); json_object_put(snapshot);
  sqlite3_stmt *q = NULL;
  assert(sqlite3_prepare_v2(store.db, "SELECT data FROM events WHERE kind='context.instructions' ORDER BY seq LIMIT 1", -1, &q, NULL) == SQLITE_OK);
  assert(sqlite3_step(q) == SQLITE_ROW && strstr((const char *)sqlite3_column_text(q, 0), "Root café")); sqlite3_finalize(q);
  assert(!unlink(child_doc) && !symlink(root_doc, child_doc));
  assert(!la_context_instructions(&store, &options, &e) && snapshots(&store) == 3); assert(!unlink(child_doc));
  assert(!mkfifo(child_doc, 0600)); assert(!la_context_instructions(&store, &options, &e)); assert(!unlink(child_doc));
  write_bytes(child_doc, "\xff", 1); assert(!la_context_instructions(&store, &options, &e));
  write_bytes(child_doc, "a\0b", 3); assert(!la_context_instructions(&store, &options, &e));
  char *large = malloc(LA_INSTRUCTION_FILE_BYTES+1); assert(large); memset(large, 'x', LA_INSTRUCTION_FILE_BYTES+1);
  write_bytes(child_doc, large, LA_INSTRUCTION_FILE_BYTES+1); assert(!la_context_instructions(&store, &options, &e));
  write_bytes(child_doc, "Scoped guidance.\n", 17);
  /* A hierarchy exceeding the aggregate limit is refused without replacing
   * the last durable snapshot or silently dropping any applicable document. */
  char deep[LA_PATH_LIMIT]; strcpy(deep, child);
  for (unsigned i = 0; i < 9; ++i) {
    char next[LA_PATH_LIMIT], doc[LA_PATH_LIMIT];
    assert(!la_join(next, deep, "next", &e) && !la_private_dir(next, &e)); strcpy(deep, next);
    assert(!la_join(doc, deep, "AGENTS.md", &e)); write_bytes(doc, large, LA_INSTRUCTION_FILE_BYTES);
  }
  options.instruction_cwd = deep;
  assert(!la_context_instructions(&store, &options, &e));
  options.instruction_cwd = project; free(large); json_object_put(intent);
  json_object *request = parse("{\"model\":\"fixture\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"tools\":[]}");
  json_object *budget = la_context_budget(request, &options, 0, &e); assert(budget && json_object_get_boolean(field(budget, "admitted")));
  assert(field(budget, "prompt_tokens_exact") == NULL);
  uint64_t reservation = json_object_get_uint64(field(budget, "reservation_tokens")); json_object_put(budget);
  options.max_total_tokens = reservation-1;
  budget = la_context_budget(request, &options, 0, &e); assert(budget && !json_object_get_boolean(field(budget, "admitted"))); json_object_put(budget);
  options.max_total_tokens = 0;
  budget = la_context_budget(request, &options, UINT64_MAX, &e); assert(budget && !json_object_get_boolean(field(budget, "admitted"))); json_object_put(budget);
  options.context_tokens = 128;
  budget = la_context_budget(request, &options, 0, &e); assert(budget && !json_object_get_boolean(field(budget, "admitted"))); json_object_put(budget);
  json_object_put(request); la_store_close(&store);
  assert(!nftw(root, remove_owned, 16, FTW_DEPTH | FTW_PHYS));
  puts("Context: inherited/scoped instruction snapshots, changed-rule preflight, bounded UTF-8 files and explicit estimated reservations passed (CPU).");
  return 0;
}
