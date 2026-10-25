/* SPDX-License-Identifier: MIT */
/* Projection/source/atomicity contracts; the generator is synthetic, no model. */
#include "compact.h"
#include <assert.h>
#include <ftw.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static json_object *field(json_object *o, const char *key) {
  json_object *v = NULL; json_object_object_get_ex(o, key, &v); return v;
}
static json_object *parse(const char *text) {
  la_error e = {{0}}; json_object *o = la_json(text, strlen(text), &e); assert(o); return o;
}
static void sql(la_store *s, const char *text) { assert(sqlite3_exec(s->db, text, NULL, NULL, NULL) == SQLITE_OK); }
static int64_t number(la_store *s, const char *text) {
  sqlite3_stmt *q = NULL; assert(sqlite3_prepare_v2(s->db, text, -1, &q, NULL) == SQLITE_OK);
  assert(sqlite3_step(q) == SQLITE_ROW); int64_t value = sqlite3_column_int64(q, 0); sqlite3_finalize(q); return value;
}
static int64_t message(la_store *s, const char *role, const char *text) {
  json_object *o = json_object_new_object(); json_object_object_add(o, "role", json_object_new_string(role));
  json_object_object_add(o, "content", json_object_new_string(text)); la_error e = {{0}};
  assert(!la_store_event(s, "message", NULL, o, &e)); json_object_put(o); return sqlite3_last_insert_rowid(s->db);
}
typedef struct { la_store *store; unsigned calls; int mode; size_t bytes, max_fragments; } generator;
static int generate(void *opaque, json_object *request, json_object **turn, la_error *e) {
  generator *g = opaque; ++g->calls; *turn = NULL;
  assert(!field(request, "tools") && !field(request, "parallel_tool_calls"));
  json_object *messages = field(request, "messages");
  json_object *last = json_object_array_get_idx(messages, json_object_array_length(messages)-1);
  json_object *source = parse(la_string(last, "content")), *parts = field(source, "fragments");
  size_t count = parts ? json_object_array_length(parts) : 1;
  assert(count && count <= 64);
  if (count > g->max_fragments) g->max_fragments = count;
  int64_t previous_seq = 0; size_t previous_end = 0;
  for (size_t i = 0; i < count; ++i) {
    json_object *part = parts ? json_object_array_get_idx(parts, i) : source;
    const char *fragment = la_string(part, "fragment");
    int64_t seq = json_object_get_int64(field(part, "source_sequence"));
    size_t offset = (size_t)json_object_get_uint64(field(part, "byte_offset"));
    size_t total = (size_t)json_object_get_uint64(field(part, "total_bytes"));
    assert(fragment && strlen(fragment) && offset < total && strlen(fragment) <= total-offset);
    assert(seq > previous_seq || (seq == previous_seq && offset == previous_end));
    previous_seq = seq; previous_end = offset+strlen(fragment);
    sqlite3_stmt *q = NULL;
    assert(sqlite3_prepare_v2(g->store->db, "SELECT data FROM events WHERE seq=?", -1, &q, NULL) == SQLITE_OK);
    sqlite3_bind_int64(q, 1, seq); assert(sqlite3_step(q) == SQLITE_ROW);
    assert((size_t)sqlite3_column_bytes(q, 0) == total);
    assert(!memcmp((const char *)sqlite3_column_text(q, 0)+offset, fragment, strlen(fragment)));
    sqlite3_finalize(q); g->bytes += strlen(fragment);
  }
  json_object_put(source);
  if (g->mode == 1) { la_fail(e, "Injected summary cancellation"); return 130; }
  *turn = parse("{\"finish_reason\":\"stop\",\"message\":{\"role\":\"assistant\",\"content\":\"Task: preserve current user intent. Original effects remain in the journal; uncertainty is not success.\"}}");
  json_object *m = field(*turn, "message");
  if (g->mode == 2) json_object_object_add(*turn, "finish_reason", json_object_new_string("length"));
  if (g->mode == 3) json_object_object_add(m, "tool_calls", json_object_new_array());
  if (g->mode == 4) json_object_object_add(m, "content", json_object_new_string(" \n"));
  return 0;
}
static int remove_owned(const char *path, const struct stat *st, int type, struct FTW *where) {
  (void)st; (void)type; (void)where; return remove(path);
}
static bool cancel(void *unused) { (void)unused; return false; }
static void crash_commit(sqlite3_context *context, int count, sqlite3_value **values) {
  (void)context; (void)count; (void)values; _exit(77);
}

int main(void) {
  char root[] = "/tmp/lie-agent-compact-XXXXXX"; assert(mkdtemp(root));
  char state[LA_PATH_LIMIT], workspace[LA_ID_BYTES], id[LA_ID_BYTES]; la_error e = {{0}}; sqlite3 *index = NULL;
  assert(!la_join(state, root, "state", &e) && !la_index_open(state, &index, &e));
  assert(!la_workspace(index, root, workspace, &e) && !la_session_create(state, index, workspace, "Compaction", root, id, &e));
  sqlite3_close(index); la_store s; assert(!la_store_open(&s, state, id, &e));
  la_run_options options = {.workspace = root, .model = "synthetic", .max_tokens = 128, .context_tokens = 8192,
                            .max_total_tokens = 16777216, .max_turns = 128};
  json_object *instructions = parse("{\"documents\":[]}");
  message(&s, "system", "Preserve this exact system message.");
  message(&s, "user", "Current task café 🙂 must remain verbatim.");
  json_object *m = parse("{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"a\"},{\"id\":\"b\"}]}");
  assert(!la_store_event(&s, "message", NULL, m, &e)); json_object_put(m);
  m = parse("{\"role\":\"tool\",\"tool_call_id\":\"b\",\"content\":\"result b\"}");
  assert(!la_store_event(&s, "message", NULL, m, &e)); json_object_put(m);
  m = parse("{\"role\":\"tool\",\"tool_call_id\":\"a\",\"content\":\"result a\"}");
  assert(!la_store_event(&s, "message", NULL, m, &e)); json_object_put(m);
  int64_t through = sqlite3_last_insert_rowid(s.db);
  message(&s, "assistant", "Recent one."); message(&s, "assistant", "Recent two.");
  generator g = {.store = &s}; json_object *p = NULL, *history = NULL;
  for (int mode = 1; mode <= 4; ++mode) {
    g.mode = mode; assert(la_compact(&s, &options, NULL, instructions, generate, &g, NULL, NULL, &p, &e) == (mode == 1 ? 130 : 1));
    assert(!p && number(&s, "SELECT count(*) FROM metadata WHERE key='context_projection'") == 0);
  }
  g.mode = 0;
  sql(&s, "CREATE TEMP TRIGGER fail_compaction BEFORE INSERT ON events WHEN NEW.kind='context.compacted' BEGIN SELECT RAISE(FAIL,'injected audit failure'); END;");
  assert(la_compact(&s, &options, NULL, instructions, generate, &g, NULL, NULL, &p, &e) == 1);
  assert(!p && number(&s, "SELECT count(*) FROM metadata WHERE key='context_projection'") == 0);
  sql(&s, "DROP TRIGGER fail_compaction");
  assert(!la_compact(&s, &options, NULL, instructions, generate, &g, NULL, NULL, &p, &e));
  assert(g.max_fragments > 1);
  assert(json_object_get_int64(field(p, "through_seq")) == through && json_object_get_int64(field(p, "source_messages")) == 5);
  assert(number(&s, "SELECT count(*) FROM events WHERE kind='message'") == 7);
  assert(!la_compact_history(&s, NULL, NULL, &history, &e) && json_object_array_length(history) == 5);
  assert(!strcmp(la_string(json_object_array_get_idx(history, 0), "content"), "Preserve this exact system message."));
  assert(strstr(la_string(json_object_array_get_idx(history, 1), "content"), "conversation_summary_data"));
  assert(!strcmp(la_string(json_object_array_get_idx(history, 2), "content"), "Current task café 🙂 must remain verbatim."));
  json_object_put(history);
  char previous[LA_ID_BYTES]; strcpy(previous, la_string(p, "id")); json_object_put(p); p = NULL;
  unsigned before = g.calls;
  assert(la_compact(&s, &options, NULL, instructions, generate, &g, NULL, NULL, &p, &e) == 3 && g.calls == before);
  message(&s, "user", "A new task replaces the old exact user anchor.");
  assert(!la_compact_history(&s, NULL, NULL, &history, &e));
  /* Tail still begins with assistant, so the old anchor remains until it too
   * becomes part of the compacted prefix. No original is deleted. */
  json_object_put(history);
  message(&s, "assistant", "New answer.");
  assert(!la_compact(&s, &options, NULL, instructions, generate, &g, NULL, NULL, &p, &e));
  assert(!strcmp(la_string(p, "previous_id"), previous)); json_object_put(p); p = NULL;
  assert(!la_compact_history(&s, NULL, NULL, &history, &e));
  assert(json_object_array_length(history) == 4);
  assert(!strcmp(la_string(json_object_array_get_idx(history, 2), "content"), "A new task replaces the old exact user anchor."));
  json_object_put(history);
  assert(la_compact_history(&s, cancel, NULL, &history, &e) == 130);

  /* Kill only this test's new writer, after inserting the projection audit but
   * before metadata/COMMIT. Reopening must recover the old pair atomically. */
  message(&s, "user", "New work before injected transaction crash.");
  message(&s, "assistant", "Retain recent reply.");
  json_object *old = la_store_metadata_get(&s, "context_projection", &e); assert(old);
  strcpy(previous, la_string(old, "id")); json_object_put(old);
  int64_t audit_count = number(&s, "SELECT count(*) FROM events WHERE kind='context.compacted'");
  int64_t original_count = number(&s, "SELECT count(*) FROM events WHERE kind='message'");
  la_store_close(&s);
  pid_t child = fork(); assert(child >= 0);
  if (!child) {
    la_store owned; assert(!la_store_open(&owned, state, id, &e)); generator child_generator = {.store = &owned};
    assert(sqlite3_create_function(owned.db, "abort_compaction", 0, SQLITE_UTF8 | SQLITE_INNOCUOUS, NULL, crash_commit, NULL, NULL) == SQLITE_OK);
    sql(&owned, "CREATE TEMP TRIGGER crash_projection AFTER INSERT ON events WHEN NEW.kind='context.compacted' BEGIN SELECT abort_compaction(); END;");
    (void)la_compact(&owned, &options, NULL, instructions, generate, &child_generator, NULL, NULL, &p, &e);
    _exit(99);
  }
  int child_status; assert(waitpid(child, &child_status, 0) == child);
  assert(WIFEXITED(child_status) && WEXITSTATUS(child_status) == 77);
  assert(!la_store_open(&s, state, id, &e)); g.store = &s;
  assert(number(&s, "SELECT count(*) FROM events WHERE kind='context.compacted'") == audit_count);
  assert(number(&s, "SELECT count(*) FROM events WHERE kind='message'") == original_count);
  old = la_store_metadata_get(&s, "context_projection", &e); assert(old && !strcmp(previous, la_string(old, "id"))); json_object_put(old);
  assert(!la_compact_history(&s, NULL, NULL, &history, &e)); json_object_put(history);
  assert(!la_compact(&s, &options, NULL, instructions, generate, &g, NULL, NULL, &p, &e));
  assert(!strcmp(la_string(p, "previous_id"), previous)); json_object_put(p); p = NULL;

  la_store_close(&s); assert(!la_store_open(&s, state, id, &e));
  assert(!la_compact_history(&s, NULL, NULL, &history, &e)); json_object_put(history);
  sql(&s, "UPDATE events SET data='{\"role\":\"user\",\"content\":\"damaged\"}' WHERE seq=2");
  la_store_close(&s); assert(!la_store_open(&s, state, id, &e));
  assert(la_compact_history(&s, NULL, NULL, &history, &e) == -1 && !history);
  sql(&s, "DELETE FROM metadata WHERE key='context_projection'");
  assert(la_compact_history(&s, NULL, NULL, &history, &e) == -1);

  /* A second session proves streaming beyond the raw-history byte ceiling. */
  la_store_close(&s); assert(!la_index_open(state, &index, &e));
  assert(!la_session_create(state, index, workspace, "Large source", root, id, &e)); sqlite3_close(index);
  assert(!la_store_open(&s, state, id, &e)); g.store = &s; g.calls = 0; g.bytes = 0;
  char *large = malloc(700001); assert(large); memset(large, 'x', 700000); large[700000] = 0;
  for (unsigned i = 0; i < 9; ++i) message(&s, i % 2 ? "assistant" : "user", large);
  free(large); options.context_tokens = 262144;
  assert(!la_store_history(&s, &e));
  assert(!la_compact(&s, &options, NULL, instructions, generate, &g, NULL, NULL, &p, &e));
  assert(g.bytes > LA_MESSAGE_LIMIT && g.calls < options.max_turns);
  json_object_put(p); p = NULL;
  assert(!la_compact_history(&s, NULL, NULL, &history, &e)); json_object_put(history);
  char op[LA_ID_BYTES]; assert(!la_id(op, &e)); m = parse("{\"name\":\"run_command\"}");
  assert(!la_effect_prepare(&s, op, op, m, &e)); json_object_put(m); before = g.calls;
  assert(la_compact(&s, &options, NULL, instructions, generate, &g, NULL, NULL, &p, &e) == 3 && g.calls == before);
  la_store_close(&s); json_object_put(instructions);
  assert(!nftw(root, remove_owned, 32, FTW_DEPTH | FTW_PHYS));
  puts("Compaction source, bundle, recovery, immutable-history and transaction contracts passed (synthetic CPU)."); return 0;
}
